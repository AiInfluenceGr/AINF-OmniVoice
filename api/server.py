"""FastAPI REST API over the master control panel (app.py).

Everything goes through ``app.ENGINE`` (the same singleton the Gradio UI
uses, guarded by the same lock), and every result is written with
``app.save_output`` into ``outputs/<date>/`` with its JSON sidecar, so clips
made by agents show up in History/Library exactly like UI clips. Saved
voices are the master's ``voices/<name>.pt`` files, managed with
``app.save_voice`` / ``app.list_voices`` / ``app.voice_meta``.

Run:  .venv\\Scripts\\python.exe -m api.server
Docs: http://127.0.0.1:8002/docs
"""
from __future__ import annotations

import base64
import io
import json
import os
import queue
import secrets
import sys
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

# Make `import app` work regardless of the launch directory.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import soundfile as sf
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

import app as app_mod

API_KEY = os.environ.get("OMNIVOICE_API_KEY", "").strip()
API_HOST = os.environ.get("OMNIVOICE_API_HOST", "127.0.0.1")
API_PORT = int(os.environ.get("OMNIVOICE_API_PORT", "8002") or 8002)
MAX_TEXT_CHARS = int(os.environ.get("OMNIVOICE_MAX_TEXT_CHARS", "5000") or 5000)
MAX_REF_SECONDS = float(os.environ.get("OMNIVOICE_MAX_REF_SECONDS", "30") or 30)
MAX_BATCH_ITEMS = int(os.environ.get("OMNIVOICE_MAX_BATCH_ITEMS", "20") or 20)

app = FastAPI(title="AINF-OmniVoice API", version="1.0.0",
              description="REST API for the OmniVoice control panel: voice design, voice cloning, batch jobs.")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:7870", "http://localhost:7870"],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "X-API-Key", "Authorization"],
)


# ---------------------------------------------------------------------------
# Auth / validation helpers
# ---------------------------------------------------------------------------
def require_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None),
) -> None:
    if not API_KEY:
        return  # unset = local dev, auth disabled
    provided = x_api_key or ""
    if not provided and authorization and authorization.startswith("Bearer "):
        provided = authorization.removeprefix("Bearer ").strip()
    if not secrets.compare_digest(provided, API_KEY):
        raise HTTPException(status_code=401, detail="invalid or missing API key")


def _valid_voice_name(name: str) -> bool:
    """Same rules as the UI (app.NAME_RE) plus no separators / dot segments."""
    return bool(app_mod.NAME_RE.match(name or "")) and "/" not in name and "\\" not in name and ".." not in name


def _check_text(text: str) -> str:
    text = (text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="text must not be empty")
    if len(text) > MAX_TEXT_CHARS:
        raise HTTPException(status_code=400, detail=f"text exceeds {MAX_TEXT_CHARS} characters")
    return text


def _save_upload(upload: UploadFile) -> Path:
    dest = Path(app_mod.OUTPUTS_DIR) / "_api_uploads"
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"{uuid.uuid4().hex}{Path(upload.filename or '.wav').suffix or '.wav'}"
    with path.open("wb") as fh:
        while chunk := upload.file.read(1024 * 1024):
            fh.write(chunk)
    return path


def _check_ref_audio(path: Path) -> None:
    try:
        info = sf.info(str(path))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"cannot read reference audio: {exc}") from exc
    if info.duration > MAX_REF_SECONDS:
        raise HTTPException(
            status_code=400,
            detail=f"reference audio is {info.duration:.1f}s; max is {MAX_REF_SECONDS}s (3-10s recommended)",
        )


def _load_voice_prompt(name: str):
    from omnivoice import VoiceClonePrompt

    pt = os.path.join(app_mod.VOICES_DIR, name + ".pt")
    if not os.path.exists(pt):
        raise HTTPException(status_code=404, detail=f"unknown voice: {name}")
    try:
        return VoiceClonePrompt.load(pt)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"failed to load voice {name}: {exc}") from exc


# ---------------------------------------------------------------------------
# Generation through the master's ENGINE (shared lock with the UI)
# ---------------------------------------------------------------------------
def generate_sync(
    text: str, *, language: str | None = None, instruct: str | None = None,
    voice_name: str | None = None, ref_audio: str | None = None, ref_text: str | None = None,
    save_as: str | None = None, speed: float | None = None, duration: float | None = None,
    num_step: int | None = None, guidance_scale: float | None = None,
    denoise: bool | None = None, normalize_text: bool = False,
) -> tuple[Path, np.ndarray, int]:
    """Generate one clip and save it via app.save_output. Returns (path, audio, sr)."""
    text = _check_text(text)
    if voice_name and (ref_audio or instruct):
        raise HTTPException(status_code=400, detail="voice_id is mutually exclusive with ref_audio/instruct")
    if voice_name and not _valid_voice_name(voice_name):
        raise HTTPException(status_code=400, detail=f"invalid voice name: {voice_name!r}")
    if save_as and not _valid_voice_name(save_as):
        raise HTTPException(status_code=400, detail=f"invalid save_as name: {save_as!r}")
    mode = "clone" if (voice_name or ref_audio) else ("design" if instruct else "auto")
    engine = app_mod.ENGINE
    with engine.lock:
        engine.busy = f"api {mode} generation"
        try:
            model = engine.ensure()
            if normalize_text:
                text = app_mod.normalize_numbers(text, language)
            cfg = app_mod.build_config(
                num_step or 32, guidance_scale if guidance_scale is not None else 2.0,
                0.1, 5.0, 0.0, 5.0, True if denoise is None else denoise,
                True, True, 15.0, 30.0, 0.1, 0.1,
            )
            kw: dict[str, Any] = {"text": text, "generation_config": cfg}
            if language and language != "Auto":
                kw["language"] = language
            if duration is not None and float(duration) > 0:
                kw["duration"] = float(duration)
            elif speed is not None and abs(float(speed) - 1.0) > 1e-6:
                kw["speed"] = float(speed)
            if instruct:
                kw["instruct"] = instruct
            params: dict[str, Any] = {
                "language": language or "Auto", "instruct": instruct or "",
                "config": cfg.__dict__, "speed": kw.get("speed", 1.0),
                "duration": kw.get("duration"), "normalize_text": bool(normalize_text),
                "via": "api",
            }
            if mode == "clone":
                if voice_name:
                    prompt = _load_voice_prompt(voice_name)
                    params["voice"] = voice_name
                else:
                    if not ref_audio:
                        raise HTTPException(status_code=400, detail="ref_audio or voice_id is required for cloning")
                    try:
                        prompt = model.create_voice_clone_prompt(
                            ref_audio=ref_audio, ref_text=(ref_text or "").strip() or None,
                            preprocess_prompt=True)
                    except Exception as exc:
                        raise HTTPException(
                            status_code=400,
                            detail=f"reference encoding failed ({exc}). Pass ref_text, or load Whisper "
                                   "on the Model tab so transcripts can be auto-generated.",
                        ) from exc
                    params["ref_text"] = prompt.ref_text
                    if save_as:
                        msg = app_mod.save_voice(prompt, save_as, ref_audio)
                        if msg.startswith("Voice not saved"):
                            raise HTTPException(status_code=400, detail=msg)
                kw["voice_clone_prompt"] = prompt
            audio = model.generate(**kw)[0]
            sr = int(model.sampling_rate)
            return Path(app_mod.save_output(audio, sr, mode, text, params)), audio, sr
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc
        finally:
            engine.busy = ""


def _wav_response(path: Path, fmt: str) -> Response:
    data = path.read_bytes()
    if fmt == "json":
        info = sf.info(str(path))
        return JSONResponse({
            "audio_base64": base64.b64encode(data).decode(),
            "sample_rate": info.samplerate, "duration_s": round(info.duration, 3),
            "format": "wav", "file": str(path.relative_to(app_mod.OUTPUTS_DIR)),
        })
    return Response(data, media_type="audio/wav",
                    headers={"Content-Disposition": f'attachment; filename="{path.name}"'})


# ---------------------------------------------------------------------------
# Health / languages
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    return {
        "status": "ok", "loaded": app_mod.ENGINE.loaded,
        "info": app_mod.ENGINE.info, "settings": app_mod.load_settings(),
        "auth_enabled": bool(API_KEY),
    }


@app.get("/v1/languages", dependencies=[Depends(require_api_key)])
def languages():
    return {"count": len(app_mod.LANGUAGES), "languages": app_mod.LANGUAGES}


# ---------------------------------------------------------------------------
# TTS
# ---------------------------------------------------------------------------
@app.post("/v1/tts", dependencies=[Depends(require_api_key)])
async def tts(
    text: str = Form(...),
    voice_id: str | None = Form(None),
    ref_audio: UploadFile | None = File(None),
    ref_text: str | None = Form(None),
    instruct: str | None = Form(None),
    language: str | None = Form(None),
    language_id: str | None = Form(None),  # alias, matches upstream batch format
    speed: float | None = Form(None),
    duration: float | None = Form(None),
    num_step: int | None = Form(None),
    guidance_scale: float | None = Form(None),
    denoise: bool | None = Form(None),
    normalize_text: bool = Form(False),
    fmt: Literal["wav", "json"] = Query("wav", alias="format"),
):
    ref_path = None
    if ref_audio is not None:
        ref_path = _save_upload(ref_audio)
        _check_ref_audio(ref_path)
    path, _audio, _sr = generate_sync(
        text, language=language or language_id, instruct=instruct,
        voice_name=voice_id, ref_audio=str(ref_path) if ref_path else None,
        ref_text=ref_text, speed=speed, duration=duration, num_step=num_step,
        guidance_scale=guidance_scale, denoise=denoise, normalize_text=normalize_text,
    )
    return _wav_response(path, fmt)


# ---------------------------------------------------------------------------
# Voices (the master's voices/ folder)
# ---------------------------------------------------------------------------
@app.post("/v1/voices", status_code=201, dependencies=[Depends(require_api_key)])
async def create_voice(
    ref_audio: UploadFile = File(...),
    ref_text: str | None = Form(None),
    name: str = Form("voice"),
):
    if not _valid_voice_name(name.strip()):
        raise HTTPException(status_code=400, detail="invalid voice name (letters, numbers, spaces, - _ .)")
    ref_path = _save_upload(ref_audio)
    _check_ref_audio(ref_path)
    engine = app_mod.ENGINE
    with engine.lock:
        engine.busy = "api voice clone"
        try:
            model = engine.ensure()
            try:
                prompt = model.create_voice_clone_prompt(
                    ref_audio=str(ref_path), ref_text=(ref_text or "").strip() or None,
                    preprocess_prompt=True)
            except Exception as exc:
                raise HTTPException(
                    status_code=400,
                    detail=f"reference encoding failed ({exc}). Pass ref_text, or load Whisper "
                           "on the Model tab so transcripts can be auto-generated.",
                ) from exc
            msg = app_mod.save_voice(prompt, name.strip(), str(ref_path))
            if msg.startswith("Voice not saved"):
                raise HTTPException(status_code=400, detail=msg)
        finally:
            engine.busy = ""
    return {"id": name.strip(), "name": name.strip(), **app_mod.voice_meta(name.strip())}


@app.get("/v1/voices", dependencies=[Depends(require_api_key)])
def list_voices():
    return {"voices": [{"id": n, "name": n, **app_mod.voice_meta(n)} for n in app_mod.list_voices()]}


@app.delete("/v1/voices/{name}", dependencies=[Depends(require_api_key)])
def delete_voice(name: str):
    if not _valid_voice_name(name):
        raise HTTPException(status_code=404, detail=f"unknown voice: {name}")
    pt = os.path.join(app_mod.VOICES_DIR, name + ".pt")
    if not os.path.exists(pt):
        raise HTTPException(status_code=404, detail=f"unknown voice: {name}")
    meta = app_mod.voice_meta(name)
    for suffix in (".pt", ".json"):
        try:
            os.unlink(os.path.join(app_mod.VOICES_DIR, name + suffix))
        except OSError:
            pass
    if meta.get("ref_audio"):
        try:
            os.unlink(os.path.join(app_mod.VOICES_DIR, meta["ref_audio"]))
        except OSError:
            pass
    return {"deleted": name}


# ---------------------------------------------------------------------------
# Batch jobs
# ---------------------------------------------------------------------------
@dataclass
class Job:
    id: str
    items: list[dict[str, Any]]
    status: str = "queued"  # queued | running | done | error
    files: list[str] = field(default_factory=list)  # paths relative to OUTPUTS_DIR
    error: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "status": self.status, "items": len(self.items),
                "files": self.files, "error": self.error, "created_at": self.created_at}


class JobManager:
    def __init__(self):
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._queue: queue.Queue[str] = queue.Queue()
        threading.Thread(target=self._run, name="omnivoice-api-jobs", daemon=True).start()

    def submit(self, items: list[dict[str, Any]]) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], items=items)
        with self._lock:
            self._jobs[job.id] = job
        self._queue.put(job.id)
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def _run(self) -> None:
        while True:
            job_id = self._queue.get()
            try:
                self._process(job_id)
            except Exception:  # never kill the worker
                import traceback; traceback.print_exc()
            finally:
                self._queue.task_done()

    def _process(self, job_id: str) -> None:
        job = self.get(job_id)
        if job is None:
            return
        job.status = "running"
        try:
            for item in job.items:
                path, _audio, _sr = generate_sync(**item)
                job.files.append(str(path.relative_to(app_mod.OUTPUTS_DIR)))
            job.status = "done"
        except Exception as exc:
            job.status = "error"
            job.error = str(exc)


jobs = JobManager()


class BatchItem(BaseModel):
    text: str = Field(..., min_length=1)
    language: str | None = None
    language_id: str | None = None
    voice_id: str | None = None
    ref_audio: str | None = None  # server-side path (local service only)
    ref_text: str | None = None
    instruct: str | None = None
    speed: float | None = None
    duration: float | None = None
    num_step: int | None = None
    guidance_scale: float | None = None
    denoise: bool | None = None
    normalize_text: bool = False


@app.post("/v1/tts/batch", status_code=202, dependencies=[Depends(require_api_key)])
def batch_tts(items: list[BatchItem]):
    if not items:
        raise HTTPException(status_code=400, detail="items must not be empty")
    if len(items) > MAX_BATCH_ITEMS:
        raise HTTPException(status_code=400, detail=f"max {MAX_BATCH_ITEMS} items per batch")
    resolved = []
    for item in items:
        kwargs = {k: v for k, v in item.model_dump().items()
                  if k not in ("language_id",) and v is not None}
        kwargs["language"] = item.language or item.language_id
        kwargs["voice_name"] = kwargs.pop("voice_id", None)
        resolved.append(kwargs)
    return jobs.submit(resolved).to_dict()


@app.get("/v1/jobs/{job_id}", dependencies=[Depends(require_api_key)])
def get_job(job_id: str):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"unknown job_id: {job_id}")
    return job.to_dict()


@app.get("/v1/jobs/{job_id}/files/{filename}", dependencies=[Depends(require_api_key)])
def get_job_file(job_id: str, filename: str):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"unknown job_id: {job_id}")
    match = next((f for f in job.files if os.path.basename(f) == filename), None)
    if not match or not filename.endswith(".wav"):
        raise HTTPException(status_code=404, detail="file not found")
    return FileResponse(Path(app_mod.OUTPUTS_DIR) / match, media_type="audio/wav", filename=filename)


# ---------------------------------------------------------------------------
# OpenAI-compatible shim: POST /v1/audio/speech
# ---------------------------------------------------------------------------
_VOICE_PRESETS = {
    "alloy": "female, low pitch", "echo": "male, low pitch",
    "fable": "male, medium pitch", "onyx": "male, very low pitch",
    "nova": "female, high pitch", "shimmer": "female, very high pitch",
}


class SpeechRequest(BaseModel):
    model: str = "omnivoice"
    input: str = Field(..., min_length=1)
    voice: str = "alloy"
    response_format: Literal["wav"] = "wav"
    speed: float = 1.0
    language: str | None = None
    instruct: str | None = None


@app.post("/v1/audio/speech", dependencies=[Depends(require_api_key)])
def audio_speech(req: SpeechRequest):
    if req.voice in app_mod.list_voices():
        path, _audio, _sr = generate_sync(req.input, language=req.language, voice_name=req.voice, speed=req.speed)
    else:
        path, _audio, _sr = generate_sync(
            req.input, language=req.language,
            instruct=req.instruct or _VOICE_PRESETS.get(req.voice, req.voice), speed=req.speed)
    return _wav_response(path, "wav")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.server:app", host=API_HOST, port=API_PORT)
