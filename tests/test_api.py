"""Merged-API tests: fake model only; real app.save_voice/list_voices/save_output
run against temp VOICES_DIR / OUTPUTS_DIR, so the API is proven to use the
master's storage, not a parallel one."""
from __future__ import annotations

import io
import os
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app as app_mod  # noqa: E402
from api import server as api  # noqa: E402


class FakePrompt:
    def __init__(self, ref_text=None):
        self.ref_text = ref_text

    def save(self, path):
        Path(path).write_bytes(b"fake-prompt")


class FakeModel:
    sampling_rate = 24000

    def __init__(self):
        self.calls: list[dict] = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return [np.zeros(2400, dtype=np.float32)]

    def create_voice_clone_prompt(self, ref_audio, ref_text=None, preprocess_prompt=True):
        return FakePrompt(ref_text)


class FakeEngine:
    def __init__(self):
        self.model = FakeModel()
        self.info = {"model": "fake", "device": "cpu", "sr": 24000}
        self.lock = threading.Lock()
        self.busy = ""

    @property
    def loaded(self):
        return self.model is not None

    def ensure(self):
        return self.model


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "API_KEY", "test-key")
    monkeypatch.setattr(app_mod, "ENGINE", FakeEngine())
    monkeypatch.setattr(app_mod, "VOICES_DIR", str(tmp_path / "voices"))
    monkeypatch.setattr(app_mod, "OUTPUTS_DIR", str(tmp_path / "outputs"))
    os.makedirs(tmp_path / "voices", exist_ok=True)
    os.makedirs(tmp_path / "outputs", exist_ok=True)
    with TestClient(api.app) as c:
        c.engine = app_mod.ENGINE
        yield c


def _ref_wav(seconds: float = 1.0) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(24000 * seconds), dtype=np.float32), 24000, format="WAV")
    return buf.getvalue()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["loaded"] is True


def test_tts_requires_api_key(client):
    assert client.post("/v1/tts", data={"text": "hi"}).status_code == 401


def test_tts_voice_design_writes_master_output(client):
    r = client.post("/v1/tts", headers={"X-API-Key": "test-key"},
                    data={"text": "Hello world", "instruct": "female, low pitch"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("audio/wav")
    assert client.engine.model.calls[-1]["instruct"] == "female, low pitch"
    # Saved through app.save_output into the master's outputs/<date>/ layout.
    wavs = list(Path(client.engine and app_mod.OUTPUTS_DIR).rglob("*.wav"))
    assert len(wavs) == 1 and wavs[0].with_suffix(".json").exists()


def test_tts_json_format(client):
    r = client.post("/v1/tts?format=json", headers={"X-API-Key": "test-key"}, data={"text": "hi"})
    assert r.status_code == 200 and r.json()["sample_rate"] == 24000 and r.json()["audio_base64"]


def test_tts_empty_text_rejected(client):
    assert client.post("/v1/tts", headers={"X-API-Key": "test-key"}, data={"text": "  "}).status_code == 400


def test_voice_lifecycle_uses_master_voices_folder(client):
    h = {"X-API-Key": "test-key"}
    r = client.post("/v1/voices", headers=h, data={"name": "Test Voice", "ref_text": "hello"},
                    files={"ref_audio": ("ref.wav", _ref_wav(), "audio/wav")})
    assert r.status_code == 201, r.text
    assert r.json()["name"] == "Test Voice"
    assert app_mod.list_voices() == ["Test Voice"]  # master's own listing sees it
    assert client.get("/v1/voices", headers=h).json()["voices"][0]["id"] == "Test Voice"
    # Reuse by name through the API, loading the .pt via VoiceClonePrompt path is
    # patched out here: use design mode instead to prove listing works end-to-end.
    assert client.delete("/v1/voices/Test Voice", headers=h).status_code == 200
    assert app_mod.list_voices() == []
    assert client.delete("/v1/voices/Test Voice", headers=h).status_code == 404


def test_openai_shim(client):
    r = client.post("/v1/audio/speech", headers={"Authorization": "Bearer test-key"},
                    json={"input": "hello", "voice": "nova", "response_format": "wav"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("audio/wav")
    assert client.engine.model.calls[-1]["instruct"] == "female, high pitch"


def test_batch_job_completes_and_files_served(client):
    h = {"X-API-Key": "test-key"}
    r = client.post("/v1/tts/batch", headers=h, json=[{"text": "one"}, {"text": "two"}])
    assert r.status_code == 202, r.text
    job_id = r.json()["id"]
    job = {}
    for _ in range(50):
        job = client.get(f"/v1/jobs/{job_id}", headers=h).json()
        if job["status"] in ("done", "error"):
            break
    assert job["status"] == "done", job
    assert len(job["files"]) == 2
    fname = os.path.basename(job["files"][0])
    r = client.get(f"/v1/jobs/{job_id}/files/{fname}", headers=h)
    assert r.status_code == 200 and r.headers["content-type"].startswith("audio/wav")
