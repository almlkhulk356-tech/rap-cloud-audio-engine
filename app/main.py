import os, uuid, shutil, subprocess, json
from pathlib import Path
from typing import Annotated
from fastapi import FastAPI, UploadFile, File, Header, HTTPException
from fastapi.responses import FileResponse

WORKDIR = Path(os.getenv("AUDIO_WORKDIR", "/data/audio"))
MAX_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", "262144000"))
API_TOKEN = os.getenv("API_TOKEN", "")
app = FastAPI(title="Rap Cloud Audio Engine", version="0.1.0")

def authorize(token: str | None):
    if not API_TOKEN:
        raise HTTPException(503, "API_TOKEN is not configured; API is locked.")
    if not token or token != API_TOKEN:
        raise HTTPException(401, "Invalid or missing API token.")

def probe(path: Path) -> dict:
    try:
        p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration,format_name:stream=codec_name,sample_rate,channels", "-of", "json", str(path)], capture_output=True, text=True, check=True)
        return json.loads(p.stdout)
    except Exception as e:
        raise HTTPException(422, f"Could not inspect audio: {e}")

@app.get("/health")
def health():
    return {"status": "ok", "service": "rap-cloud-audio-engine"}

@app.post("/v1/analyze")
def analyze(file: UploadFile = File(...), authorization: Annotated[str | None, Header()] = None):
    authorize(authorization.removeprefix("Bearer ").strip() if authorization else None)
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".wav", ".flac", ".aiff", ".aif"}:
        raise HTTPException(415, "Supported formats: WAV, FLAC, AIFF.")
    job_id = uuid.uuid4().hex
    folder = WORKDIR / job_id
    folder.mkdir(parents=True, exist_ok=False)
    target = folder / f"original{suffix}"
    total = 0
    try:
        with target.open("wb") as out:
            while chunk := file.file.read(1024 * 1024):
                total += len(chunk)
                if total > MAX_BYTES:
                    raise HTTPException(413, "Upload exceeds configured size limit.")
                out.write(chunk)
        return {"job_id": job_id, "filename": file.filename, "bytes": total, "metadata": probe(target), "status": "uploaded"}
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise

@app.post("/v1/process/{job_id}")
def process(job_id: str, authorization: Annotated[str | None, Header()] = None):
    authorize(authorization.removeprefix("Bearer ").strip() if authorization else None)
    folder = WORKDIR / job_id
    if not folder.is_dir() or folder.parent != WORKDIR:
        raise HTTPException(404, "Job not found.")
    source = next((p for p in folder.glob("original.*") if p.is_file()), None)
    if source is None:
        raise HTTPException(404, "Original audio not found.")
    try:
        from pedalboard import Pedalboard, HighpassFilter, Compressor, Reverb, Limiter
        from pedalboard.io import AudioFile
        output = folder / "processed.wav"
        board = Pedalboard([HighpassFilter(cutoff_frequency_hz=75), Compressor(threshold_db=-18, ratio=3), Reverb(room_size=0.12, wet_level=0.08), Limiter(threshold_db=-1.0)])
        with AudioFile(str(source)) as f:
            audio, sample_rate = f.read(f.frames), f.samplerate
        effected = board(audio, sample_rate)
        with AudioFile(str(output), "w", sample_rate, effected.shape[0]) as f:
            f.write(effected)
        return {"job_id": job_id, "status": "processed", "download": f"/v1/download/{job_id}"}
    except ImportError:
        raise HTTPException(503, "Audio processing dependencies are unavailable.")
    except Exception as e:
        raise HTTPException(500, f"Processing failed: {e}")

@app.get("/v1/download/{job_id}")
def download(job_id: str, authorization: Annotated[str | None, Header()] = None):
    authorize(authorization.removeprefix("Bearer ").strip() if authorization else None)
    path = WORKDIR / job_id / "processed.wav"
    if not path.is_file():
        raise HTTPException(404, "Processed file not found.")
    return FileResponse(path, media_type="audio/wav", filename=f"{job_id}-processed.wav")
