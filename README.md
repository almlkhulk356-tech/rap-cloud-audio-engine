# Rap Cloud Audio Engine

Cloud API for rap-vocal processing, stem mixing, pitch correction and loudness-controlled exports.

## Current engine features

- WAV, FLAC, AIFF, MP3, M4A and OGG ingestion through FFmpeg.
- Original uploads are retained separately from decoded working audio.
- Vocal chain: high-pass filtering, corrective EQ, compression, sibilance control, reverb, delay, chorus and stereo width.
- Verse, chorus, ad-lib, clean and master processing profiles.
- Optional scale-aware pitch correction (key + scale + strength).
- Vocal + instrumental mixing with gentle vocal-presence ducking.
- Optional doubles and ad-lib stem layers.
- Loudness normalization and oversampled peak ceiling control.
- 24-bit WAV and FLAC exports.
- Upload and duration limits; temporary job folders expire after seven days.

## API

All endpoints except `GET /` and `GET /health` require:

```
Authorization: Bearer YOUR_API_TOKEN
```

### 1. Analyze and upload a vocal

`POST /v1/analyze` — multipart field `file`.

Returns a `job_id`, source metadata, duration, peak, RMS, clipping estimate and integrated LUFS where measurable.

### 2. Process a vocal

`POST /v1/process/{job_id}` — JSON body:

```json
{
  "preset": "verse",
  "autotune": true,
  "key": "C",
  "scale": "minor",
  "autotune_strength": 0.65,
  "target_lufs": -9.5,
  "stereo_width": 1.12
}
```

Presets: `verse`, `chorus`, `adlib`, `master`, `clean`.

Pitch correction is an automatic scale-snap effect based on librosa YIN pitch tracking. It is not Antares Auto-Tune and is not a substitute for manual tuning on difficult performances.

### 3. Mix stems

`POST /v1/mix` — multipart fields:

- Required: `vocal`, `instrumental`
- Optional: `doubles`, `adlibs`
- Optional form values: `preset` (verse/chorus/adlib), `target_lufs`, `autotune`, `key`, `scale`

The service returns the full mix plus downloadable vocal, instrumental, doubles and ad-lib stems when supplied.

### 4. Download

`GET /v1/download/{job_id}?format=wav&file=full-mix`

Formats: `wav`, `flac`.

File names: `processed`, `full-mix`, `vocal-stem`, `instrumental-stem`, `doubles-stem`, `adlibs-stem`.

### 5. Health and interactive docs

- `GET /health`
- `/docs` — OpenAPI / Swagger UI

## Important engineering notes

This is a first production-oriented DSP release, not a claim of finished commercial-grade mastering. The mix endpoint expects already-separated vocal and instrumental stems; source separation, advanced formant-preserving tuning, vocal comping, automation lanes, reference-track matching and true-peak limiting with a dedicated mastering limiter remain future upgrades. Final quality must be checked by listening to the actual song and its stems.

Keep `API_TOKEN` private. Do not place it in a browser app or share it in chat. Use HTTPS for all remote requests.
