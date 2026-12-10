from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

WORKDIR = Path(os.getenv("AUDIO_WORKDIR", "/data/audio"))
MAX_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", "262144000"))
MAX_SECONDS = int(os.getenv("MAX_AUDIO_SECONDS", "900"))
JOB_RETENTION_SECONDS = int(os.getenv("JOB_RETENTION_SECONDS", "604800"))
API_TOKEN = os.getenv("API_TOKEN", "")
SAMPLE_RATE = 48000
ALLOWED = {".wav", ".flac", ".aiff", ".aif", ".mp3", ".m4a", ".ogg"}
WORKDIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Rap Cloud Audio Engine",
    version="0.2.0",
    description="Cloud rap vocal processing, pitch correction, mixing and mastering API.",
)


def cleanup_old_jobs() -> None:
    cutoff = time.time() - JOB_RETENTION_SECONDS
    for item in WORKDIR.iterdir():
        try:
            if item.is_dir() and item.stat().st_mtime < cutoff:
                shutil.rmtree(item, ignore_errors=True)
        except OSError:
            continue


def authorize(token: str | None) -> None:
    if not API_TOKEN:
        raise HTTPException(503, "API_TOKEN is not configured; API is locked.")
    value = token.removeprefix("Bearer ").strip() if token else ""
    if not value or value != API_TOKEN:
        raise HTTPException(401, "Invalid or missing API token.")


def safe_job(job_id: str) -> Path:
    if not job_id or len(job_id) != 32 or any(c not in "0123456789abcdef" for c in job_id):
        raise HTTPException(404, "Job not found.")
    folder = WORKDIR / job_id
    if not folder.is_dir():
        raise HTTPException(404, "Job not found.")
    return folder


def probe(path: Path) -> dict:
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "format=duration,format_name:stream=codec_name,sample_rate,channels",
             "-of", "json", str(path)],
            capture_output=True, text=True, check=True, timeout=30,
        )
        data = json.loads(result.stdout)
        duration = float(data.get("format", {}).get("duration") or 0)
        if duration <= 0 or duration > MAX_SECONDS:
            raise HTTPException(413, f"Audio duration must be between 0 and {MAX_SECONDS} seconds.")
        return data
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(422, f"Could not inspect audio: {exc}")


def decode_audio(source: Path, target: Path) -> None:
    try:
        subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
             "-i", str(source), "-vn", "-ac", "2", "-ar", str(SAMPLE_RATE),
             "-c:a", "pcm_f32le", str(target)],
            capture_output=True, check=True, timeout=240,
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(408, "Audio decoding timed out.")
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.decode("utf-8", "ignore")[-1200:] if exc.stderr else "Unsupported audio."
        raise HTTPException(422, f"Audio decode failed: {detail}")


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return np.nan_to_num(data.T, copy=False), int(sr)


def dbfs(value: float) -> float:
    return float(20.0 * math.log10(max(float(value), 1e-9)))


def audio_metrics(audio: np.ndarray, sr: int) -> dict:
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
    metrics = {
        "duration_seconds": round(audio.shape[1] / sr, 3),
        "sample_rate": sr,
        "channels": int(audio.shape[0]),
        "sample_peak_dbfs": round(dbfs(peak), 2),
        "rms_dbfs": round(dbfs(rms), 2),
        "clipped_samples_percent": round(float(np.mean(np.abs(audio) >= 0.999)) * 100, 5),
    }
    try:
        import pyloudnorm as pyln
        meter = pyln.Meter(sr)
        metrics["integrated_lufs"] = round(float(meter.integrated_loudness(audio.T)), 2)
    except Exception:
        metrics["integrated_lufs"] = None
    return metrics


def de_ess(audio: np.ndarray, sr: int, amount: float = 0.55) -> np.ndarray:
    """Gentle split-band sibilance control; leaves the original low/mid signal intact."""
    if amount <= 0 or sr < 19000:
        return audio
    from scipy.signal import butter, sosfilt
    from scipy.ndimage import uniform_filter1d
    low = 5200.0
    high = min(9500.0, sr * 0.46)
    if high <= low:
        return audio
    sos = butter(3, [low, high], btype="bandpass", fs=sr, output="sos")
    band = sosfilt(sos, audio, axis=1)
    frame = max(128, int(sr * 0.012))
    power = np.mean(band * band, axis=0)
    env = np.sqrt(np.maximum(1e-12, uniform_filter1d(power, size=frame, mode="nearest")))
    threshold = 0.055
    reduction = np.clip((env - threshold) / max(threshold, 1e-6), 0, 0.72) * amount
    return audio - band * reduction[None, :]


SCALES = {
    "chromatic": list(range(12)),
    "major": [0, 2, 4, 5, 7, 9, 11],
    "minor": [0, 2, 3, 5, 7, 8, 10],
    "harmonic_minor": [0, 2, 3, 5, 7, 8, 11],
    "pentatonic_minor": [0, 3, 5, 7, 10],
}
NOTES = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3,
         "E": 4, "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8,
         "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11}


def pitch_correct(audio: np.ndarray, sr: int, key: str, scale: str, strength: float) -> np.ndarray:
    if strength <= 0:
        return audio
    try:
        import librosa
    except Exception as exc:
        raise HTTPException(503, f"Pitch correction engine unavailable: {exc}")
    if key not in NOTES or scale not in SCALES:
        raise HTTPException(422, "Use a supported musical key and scale.")
    hop = int(sr * 0.12)
    win = int(sr * 0.24)
    if audio.shape[1] < int(sr * 0.25):
        return audio
    shifts: list[tuple[int, int, float]] = []
    allowed = SCALES[scale]
    for start in range(0, max(1, audio.shape[1] - win + 1), hop):
        end = min(audio.shape[1], start + win)
        mono = np.mean(audio[:, start:end], axis=0)
        if len(mono) < 2048:
            continue
        try:
            f0 = librosa.yin(mono, fmin=75, fmax=650, sr=sr, frame_length=2048, hop_length=512)
            voiced = f0[(f0 >= 75) & (f0 <= 650)]
            if len(voiced) < 2:
                continue
            midi = 69.0 + 12.0 * np.log2(float(np.median(voiced)) / 440.0)
            candidates = [key_midi + octave * 12 + interval
                          for octave in range(2, 7) for interval in allowed
                          for key_midi in [NOTES[key]]]
            target = min(candidates, key=lambda note: abs(note - midi))
            shift = float(np.clip((target - midi) * strength, -3.5, 3.5))
            if abs(shift) >= 0.08:
                shifts.append((start, end, shift))
        except Exception:
            continue
    if not shifts:
        return audio
    output = np.zeros_like(audio, dtype=np.float32)
    weights = np.zeros(audio.shape[1], dtype=np.float32)
    for start, end, shift in shifts:
        segment = audio[:, start:end]
        window = np.hanning(max(3, end - start)).astype(np.float32)
        if len(window) != end - start:
            window = np.ones(end - start, dtype=np.float32)
        for channel in range(audio.shape[0]):
            tuned = librosa.effects.pitch_shift(segment[channel], sr=sr, n_steps=shift)
            output[channel, start:end] += tuned[:end-start] * window
        weights[start:end] += window
    untouched = weights <= 1e-6
    output /= np.maximum(weights[None, :], 1e-6)
    output[:, untouched] = audio[:, untouched]
    return output.astype(np.float32)


def stereo_width(audio: np.ndarray, width: float) -> np.ndarray:
    if audio.shape[0] < 2 or width == 1:
        return audio
    width = float(np.clip(width, 0.5, 1.5))
    left, right = audio[0], audio[1]
    mid = (left + right) * 0.5
    side = (left - right) * 0.5 * width
    return np.stack([mid + side, mid - side]).astype(np.float32)


def pedal_process(audio: np.ndarray, sr: int, preset: str, options: dict) -> np.ndarray:
    from pedalboard import (
        Pedalboard, HighpassFilter, LowShelfFilter, PeakFilter, HighShelfFilter,
        Compressor, Reverb, Limiter, Chorus, Delay, Distortion, Gain,
    )
    if preset not in {"verse", "chorus", "adlib", "master", "clean"}:
        raise HTTPException(422, "Preset must be verse, chorus, adlib, master or clean.")
    if preset == "master":
        chain = Pedalboard([
            LowShelfFilter(cutoff_frequency_hz=90, gain_db=-1.2),
            PeakFilter(cutoff_frequency_hz=280, gain_db=-1.0, q=0.8),
            PeakFilter(cutoff_frequency_hz=3200, gain_db=1.0, q=0.8),
            Compressor(threshold_db=-14, ratio=2.0, attack_ms=25, release_ms=180),
            Limiter(threshold_db=-1.0, release_ms=100),
        ])
        return chain(audio, sr).astype(np.float32)
    hp = float(options.get("highpass_hz", 80 if preset == "verse" else 90))
    comp = float(options.get("compression", 1.0))
    wet = float(options.get("reverb", 0.07 if preset == "verse" else 0.18))
    delay_mix = float(options.get("delay", 0.0 if preset == "verse" else 0.08))
    chain = [
        HighpassFilter(cutoff_frequency_hz=float(np.clip(hp, 40, 180))),
        LowShelfFilter(cutoff_frequency_hz=150, gain_db=-1.5),
        PeakFilter(cutoff_frequency_hz=350, gain_db=-1.5, q=1.0),
        PeakFilter(cutoff_frequency_hz=4200, gain_db=2.0 if preset != "adlib" else 1.0, q=0.85),
        HighShelfFilter(cutoff_frequency_hz=10500, gain_db=1.2),
        Compressor(threshold_db=-20, ratio=float(np.clip(2.5 * comp, 1.5, 6.0)),
                   attack_ms=8, release_ms=90),
    ]
    if preset in {"chorus", "adlib"}:
        chain.append(Chorus(rate_hz=0.7, depth=0.22, centre_delay_ms=8, feedback=0.08, mix=0.12))
    if delay_mix > 0:
        chain.append(Delay(delay_seconds=0.24, feedback=0.18, mix=float(np.clip(delay_mix, 0, 0.3))))
    chain.append(Reverb(room_size=0.22 if preset == "verse" else 0.42,
                        damping=0.55, wet_level=float(np.clip(wet, 0, 0.35)),
                        dry_level=0.9, width=0.9))
    chain.append(Limiter(threshold_db=-1.5, release_ms=80))
    result = Pedalboard(chain)(audio, sr).astype(np.float32)
    result = de_ess(result, sr, float(np.clip(options.get("de_ess", 0.55), 0, 1)))
    if preset in {"chorus", "adlib"}:
        result = stereo_width(result, float(options.get("stereo_width", 1.18)))
    return result


def loudness_master(audio: np.ndarray, sr: int, target_lufs: float = -9.5,
                    ceiling_db: float = -1.0) -> tuple[np.ndarray, dict]:
    target_lufs = float(np.clip(target_lufs, -16, -7))
    ceiling_db = float(np.clip(ceiling_db, -2.0, -0.3))
    result = audio.astype(np.float32)
    before = audio_metrics(result, sr)
    try:
        import pyloudnorm as pyln
        meter = pyln.Meter(sr)
        loudness = float(meter.integrated_loudness(result.T))
        if math.isfinite(loudness):
            result *= 10 ** ((target_lufs - loudness) / 20)
    except Exception:
        pass
    from scipy.signal import resample_poly
    oversampled_peak = float(np.max(np.abs(resample_poly(result, 4, 1, axis=1))))
    ceiling = 10 ** (ceiling_db / 20)
    if oversampled_peak > ceiling:
        result *= ceiling / oversampled_peak
    after = audio_metrics(result, sr)
    return result.astype(np.float32), {
        "before": before, "after": after,
        "target_lufs": target_lufs, "true_peak_ceiling_db": ceiling_db,
    }


def write_outputs(folder: Path, audio: np.ndarray, sr: int, prefix: str = "processed") -> dict:
    wav = folder / f"{prefix}.wav"
    flac = folder / f"{prefix}.flac"
    sf.write(str(wav), audio.T, sr, subtype="PCM_24", format="WAV")
    sf.write(str(flac), audio.T, sr, subtype="PCM_24", format="FLAC")
    return {"wav": f"/v1/download/{folder.name}?format=wav&file={prefix}",
            "flac": f"/v1/download/{folder.name}?format=flac&file={prefix}"}


class ProcessOptions(BaseModel):
    preset: Literal["verse", "chorus", "adlib", "master", "clean"] = "verse"
    autotune: bool = False
    key: str = "C"
    scale: str = "minor"
    autotune_strength: float = Field(default=0.65, ge=0, le=1)
    target_lufs: float = Field(default=-9.5, ge=-16, le=-7)
    reverb: float | None = Field(default=None, ge=0, le=0.35)
    delay: float | None = Field(default=None, ge=0, le=0.3)
    stereo_width: float = Field(default=1.12, ge=0.5, le=1.5)


@app.get("/studio", response_class=HTMLResponse)
def studio():
    return HTMLResponse("""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rap Cloud Studio</title><style>
:root{color-scheme:dark;font-family:Inter,system-ui,sans-serif;background:#0b0d12;color:#f2f4f8}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 85% 0%,#20243b 0,#0b0d12 45%);min-height:100vh}
main{max-width:820px;margin:0 auto;padding:28px 16px 60px}.brand{font-size:12px;letter-spacing:3px;color:#9ba6c7}
h1{font-size:clamp(28px,6vw,46px);margin:8px 0}.sub{color:#aab1c3;line-height:1.5}
.panel{background:#141823;border:1px solid #2a3142;border-radius:18px;padding:20px;margin-top:18px}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
label{display:block;font-size:13px;color:#c5ccdc;margin-bottom:7px}
input,select{width:100%;padding:12px;border:1px solid #394258;border-radius:10px;background:#0c111b;color:#fff}
input[type=file]{font-size:12px;padding:10px}input[type=checkbox]{width:auto;accent-color:#a7b7ff}
.check{display:flex;gap:9px;align-items:center;margin-top:12px;color:#d7dced}
button{border:0;border-radius:12px;padding:14px 18px;background:#c9d3ff;color:#11182a;font-weight:800;width:100%;margin-top:18px}
button:disabled{opacity:.5}small{color:#9da7bc}.result{white-space:pre-wrap;overflow-wrap:anywhere;color:#dce4ff}
.links{display:flex;flex-wrap:wrap;gap:9px}.links button{width:auto;margin:6px 0;background:#252f49;color:#eaf0ff}
#status{margin-top:14px;color:#cbd5f5}.warn{font-size:12px;color:#f2c98b;margin-top:12px}
@media(max-width:600px){.grid{grid-template-columns:1fr}.panel{padding:16px}}
</style></head><body><main>
<div class="brand">RAP CLOUD AUDIO ENGINE</div><h1>Rap Studio</h1>
<p class="sub">Upload your dry vocal and beat, choose a vocal chain, and export WAV / FLAC stems. Your API key stays in this page's memory and is not saved.</p>
<section class="panel">
<div class="grid">
<div><label>Private API token</label><input id="token" type="password" autocomplete="off" placeholder="Paste your Railway API_TOKEN"></div>
<div><label>Workflow</label><select id="mode"><option value="mix">Full song mix (vocal + beat)</option><option value="vocal">Process one vocal track</option></select></div>
<div><label>Lead vocal file</label><input id="vocal" type="file" accept="audio/*"></div>
<div id="beatWrap"><label>Instrumental / beat</label><input id="beat" type="file" accept="audio/*"></div>
<div><label>Doubles (optional)</label><input id="doubles" type="file" accept="audio/*"></div>
<div><label>Ad-libs (optional)</label><input id="adlibs" type="file" accept="audio/*"></div>
<div><label>Vocal preset</label><select id="preset"><option value="verse">Verse — tight / upfront</option><option value="chorus" selected>Chorus — wide / layered</option><option value="adlib">Ad-libs — space / delay</option><option value="master">Master only</option><option value="clean">Clean</option></select></div>
<div><label>Target loudness (LUFS)</label><select id="lufs"><option value="-9.5" selected>-9.5 LUFS — rap loud</option><option value="-10.5">-10.5 LUFS</option><option value="-12">-12 LUFS — more headroom</option><option value="-14">-14 LUFS — streaming reference</option></select></div>
<div><label>Musical key</label><select id="key"><option>C</option><option>C#</option><option>D</option><option>Eb</option><option>E</option><option>F</option><option>F#</option><option>G</option><option>Ab</option><option>A</option><option>Bb</option><option>B</option></select></div>
<div><label>Scale</label><select id="scale"><option value="minor" selected>Minor</option><option value="major">Major</option><option value="harmonic_minor">Harmonic minor</option><option value="pentatonic_minor">Minor pentatonic</option><option value="chromatic">Chromatic</option></select></div>
</div>
<label class="check"><input id="tune" type="checkbox"> Enable automatic pitch correction</label>
<p class="warn">For best results use a clean, dry lead vocal and a separate instrumental. This pitch correction is a scale-snap effect, not Antares Auto-Tune.</p>
<button id="run">ENGINEER MY TRACK</button><div id="status"></div>
</section>
<section class="panel" id="output" hidden><h2>Session report</h2><div class="result" id="report"></div><h3>Downloads</h3><div class="links" id="links"></div></section>
</main><script>
const $=id=>document.getElementById(id), mode=$('mode');
mode.addEventListener('change',()=>{$('beatWrap').style.display=mode.value==='mix'?'block':'none';});
$('run').addEventListener('click',async()=>{
 const token=$('token').value.trim(), vocal=$('vocal').files[0], beat=$('beat').files[0];
 if(!token||!vocal){$('status').textContent='Enter the API token and choose a lead vocal.';return;}
 if(mode.value==='mix'&&!beat){$('status').textContent='Choose the instrumental file for a full mix.';return;}
 const btn=$('run');btn.disabled=true;$('status').textContent='Uploading and processing… please keep this page open.';
 $('output').hidden=true;$('links').innerHTML='';
 const headers={Authorization:'Bearer '+token};
 try{
  let result;
  if(mode.value==='mix'){
   const fd=new FormData();fd.append('vocal',vocal);fd.append('instrumental',beat);
   if($('doubles').files[0])fd.append('doubles',$('doubles').files[0]);
   if($('adlibs').files[0])fd.append('adlibs',$('adlibs').files[0]);
   fd.append('preset',$('preset').value==='master'?'chorus':$('preset').value);
   fd.append('target_lufs',$('lufs').value);fd.append('autotune',$('tune').checked?'true':'false');
   fd.append('key',$('key').value);fd.append('scale',$('scale').value);
   const res=await fetch('/v1/mix',{method:'POST',headers,body:fd});
   result=await res.json();if(!res.ok)throw new Error(result.detail||'Mix failed');
  }else{
   const fd=new FormData();fd.append('file',vocal);
   const a=await fetch('/v1/analyze',{method:'POST',headers,body:fd});
   const analysis=await a.json();if(!a.ok)throw new Error(analysis.detail||'Upload / analysis failed');
   const opts={preset:$('preset').value,autotune:$('tune').checked,key:$('key').value,scale:$('scale').value,target_lufs:Number($('lufs').value)};
   const b=await fetch('/v1/process/'+analysis.job_id,{method:'POST',headers:{...headers,'Content-Type':'application/json'},body:JSON.stringify(opts)});
   result=await b.json();if(!b.ok)throw new Error(result.detail||'Processing failed');
   result.source_analysis=analysis.analysis;
  }
  $('report').textContent=JSON.stringify(result,null,2);
  const addOne=(name,fmt,url)=>{const b=document.createElement('button');b.textContent='Download '+name+' '+fmt.toUpperCase();
   b.onclick=async()=>{b.disabled=true;try{const r=await fetch(url,{headers});if(!r.ok)throw new Error('Download failed');const blob=await r.blob();const u=URL.createObjectURL(blob);const a=document.createElement('a');a.href=u;a.download=name.replaceAll(' ','-')+'.'+fmt;a.click();URL.revokeObjectURL(u);}catch(e){alert(e.message)}finally{b.disabled=false}};
   $('links').appendChild(b);};
  const add=(name,obj)=>{if(typeof obj==='string'){addOne((name==='wav'||name==='flac')?'full mix':name,name,obj);return;}if(!obj)return;for(const fmt of ['wav','flac'])if(obj[fmt])addOne(name,fmt,obj[fmt]);};
  if(result.downloads){for(const [name,obj] of Object.entries(result.downloads))add(name.replaceAll('_',' '),obj);}
  $('output').hidden=false;$('status').textContent='Processing finished. Check the report and download your files.';
 }catch(e){$('status').textContent='Error: '+e.message;}finally{btn.disabled=false;}
});
</script></body></html>""")
 
 
@app.get("/")
def root():
    return {"service": "Rap Cloud Audio Engine", "version": app.version,
            "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    return {"status": "ok", "service": "rap-cloud-audio-engine",
            "engine_version": app.version, "sample_rate": SAMPLE_RATE,
            "features": ["vocal_eq", "compression", "de_essing", "reverb",
                         "delay", "chorus", "stereo_width", "pitch_correction",
                         "loudness_mastering", "wav", "flac"]}


@app.post("/v1/analyze")
def analyze(file: UploadFile = File(...),
            authorization: Annotated[str | None, Header()] = None):
    authorize(authorization)
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(415, f"Supported formats: {', '.join(sorted(ALLOWED))}")
    cleanup_old_jobs()
    job_id = uuid.uuid4().hex
    folder = WORKDIR / job_id
    folder.mkdir(parents=True, exist_ok=False)
    source = folder / f"original{suffix}"
    total = 0
    try:
        with source.open("wb") as out:
            while chunk := file.file.read(1024 * 1024):
                total += len(chunk)
                if total > MAX_BYTES:
                    raise HTTPException(413, "Upload exceeds configured size limit.")
                out.write(chunk)
        metadata = probe(source)
        working = folder / "working.wav"
        decode_audio(source, working)
        audio, sr = load_audio(working)
        report = {"job_id": job_id, "filename": file.filename, "bytes": total,
                  "metadata": metadata, "analysis": audio_metrics(audio, sr),
                  "status": "uploaded"}
        (folder / "analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise


@app.post("/v1/process/{job_id}")
def process(job_id: str, options: ProcessOptions | None = None,
            authorization: Annotated[str | None, Header()] = None):
    authorize(authorization)
    folder = safe_job(job_id)
    working = folder / "working.wav"
    if not working.is_file():
        raise HTTPException(404, "Decoded source audio not found.")
    opts = options or ProcessOptions()
    audio, sr = load_audio(working)
    settings = {"compression": 1.0, "de_ess": 0.6, "stereo_width": opts.stereo_width}
    if opts.reverb is not None:
        settings["reverb"] = opts.reverb
    if opts.delay is not None:
        settings["delay"] = opts.delay
    tuned = pitch_correct(audio, sr, opts.key, opts.scale, opts.autotune_strength) if opts.autotune else audio
    effected = pedal_process(tuned, sr, opts.preset, settings)
    report = None
    if opts.preset == "master":
        effected, report = loudness_master(effected, sr, opts.target_lufs)
    links = write_outputs(folder, effected, sr)
    result = {"job_id": job_id, "status": "processed", "preset": opts.preset,
              "autotune": opts.autotune, "pitch_correction": "librosa_yin_scale_snap" if opts.autotune else "off",
              "metrics": audio_metrics(effected, sr), "mastering": report, "downloads": links}
    (folder / "process.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


@app.post("/v1/mix")
def mix(vocal: UploadFile = File(...), instrumental: UploadFile = File(...),
        doubles: UploadFile | None = File(None), adlibs: UploadFile | None = File(None),
        preset: str = Form("chorus"), target_lufs: float = Form(-9.5),
        autotune: bool = Form(False), key: str = Form("C"), scale: str = Form("minor"),
        authorization: Annotated[str | None, Header()] = None):
    authorize(authorization)
    if preset not in {"verse", "chorus", "adlib"}:
        raise HTTPException(422, "Vocal preset must be verse, chorus or adlib.")
    job_id = uuid.uuid4().hex
    folder = WORKDIR / job_id
    folder.mkdir(parents=True, exist_ok=False)
    try:
        decoded_files = {}
        for label, upload in (("vocal", vocal), ("instrumental", instrumental),
                              ("doubles", doubles), ("adlibs", adlibs)):
            if upload is None:
                continue
            suffix = Path(upload.filename or "").suffix.lower()
            if suffix not in ALLOWED:
                raise HTTPException(415, f"Unsupported {label} format.")
            source = folder / f"{label}-original{suffix}"
            total = 0
            with source.open("wb") as out:
                while chunk := upload.file.read(1024 * 1024):
                    total += len(chunk)
                    if total > MAX_BYTES:
                        raise HTTPException(413, f"{label} exceeds upload limit.")
                    out.write(chunk)
            probe(source)
            decoded = folder / f"{label}.wav"
            decode_audio(source, decoded)
            decoded_files[label] = decoded
        vox, sr = load_audio(decoded_files["vocal"])
        beat, _ = load_audio(decoded_files["instrumental"])
        if vox.shape[0] == 1:
            vox = np.repeat(vox, 2, axis=0)
        if beat.shape[0] == 1:
            beat = np.repeat(beat, 2, axis=0)
        length = max(vox.shape[1], beat.shape[1])
        vox = np.pad(vox, ((0, 0), (0, max(0, length - vox.shape[1]))))
        beat = np.pad(beat, ((0, 0), (0, max(0, length - beat.shape[1]))))
        if autotune:
            vox = pitch_correct(vox, sr, key, scale, 0.65)
        vox = pedal_process(vox, sr, preset, {"compression": 1.0, "de_ess": 0.65,
                             "reverb": 0.13 if preset == "verse" else 0.22,
                             "delay": 0.03 if preset == "verse" else 0.1,
                             "stereo_width": 1.18})
        # Gentle vocal-presence ducking on the instrumental, not full-band pumping.
        from scipy.signal import butter, sosfilt
        from scipy.ndimage import uniform_filter1d
        sos = butter(2, [1800, min(6500, sr * 0.45)], btype="bandpass", fs=sr, output="sos")
        vox_band = sosfilt(sos, vox, axis=1)
        envelope = np.sqrt(np.mean(vox_band * vox_band, axis=0) + 1e-9)
        smooth = uniform_filter1d(envelope, size=min(2400, max(1, len(envelope))), mode="nearest")
        duck_db = np.clip((smooth - 0.012) * 35, 0, 2.2)
        beat *= (10 ** (-duck_db / 20))[None, :]
        beat = pedal_process(beat, sr, "clean", {"highpass_hz": 28, "compression": 0.7,
                              "reverb": 0, "delay": 0, "de_ess": 0})
        mixed = beat * 0.82 + vox * 0.92
        stem_reports = {}
        for label, layer_preset, gain in (("doubles", "chorus", 0.62), ("adlibs", "adlib", 0.72)):
            if label not in decoded_files:
                continue
            layer, _ = load_audio(decoded_files[label])
            if layer.shape[0] == 1:
                layer = np.repeat(layer, 2, axis=0)
            layer = np.pad(layer, ((0, 0), (0, max(0, length - layer.shape[1]))))[:, :length]
            layer = pedal_process(layer, sr, layer_preset, {
                "compression": 1.0, "de_ess": 0.6,
                "reverb": 0.2 if label == "doubles" else 0.28,
                "delay": 0.1 if label == "adlibs" else 0.04,
                "stereo_width": 1.3,
            })
            mixed += layer * gain
            stem_reports[label] = audio_metrics(layer, sr)
            write_outputs(folder, layer, sr, f"{label}-stem")
        mixed, mastering = loudness_master(mixed, sr, target_lufs, -1.0)
        links = write_outputs(folder, mixed, sr, "full-mix")
        links["vocal_stem"] = write_outputs(folder, vox, sr, "vocal-stem")
        links["instrumental_stem"] = write_outputs(folder, beat, sr, "instrumental-stem")
        result = {"job_id": job_id, "status": "mixed", "preset": preset,
                  "autotune": autotune, "sample_rate": sr,
                  "vocal_metrics": audio_metrics(vox, sr),
                  "instrumental_metrics": audio_metrics(beat, sr),
                  "optional_stems": stem_reports,
                  "mix_metrics": audio_metrics(mixed, sr),
                  "mastering": mastering, "downloads": links}
        (folder / "mix.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise


@app.get("/v1/download/{job_id}")
def download(job_id: str, format: str = "wav", file: str = "processed",
             authorization: Annotated[str | None, Header()] = None):
    authorize(authorization)
    folder = safe_job(job_id)
    if format not in {"wav", "flac"} or file not in {
        "processed", "full-mix", "vocal-stem", "instrumental-stem", "doubles-stem", "adlibs-stem"
    }:
        raise HTTPException(400, "Invalid download selection.")
    path = folder / f"{file}.{format}"
    if not path.is_file():
        raise HTTPException(404, "Processed file not found.")
    return FileResponse(path, media_type="audio/wav" if format == "wav" else "audio/flac",
                        filename=f"{job_id}-{file}.{format}")
