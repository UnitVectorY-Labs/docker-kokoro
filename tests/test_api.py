from io import BytesIO
import os
import subprocess
import wave
from types import SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np
import pytest

import json

from server import (
    create_app, KokoroEngine, MAX_BODY_BYTES, MAX_INPUT_CHARS,
    apply_pronunciations, load_pronunciations,
)


class FakeEngine:
    voices = {"af_heart": object()}

    def synthesize(self, text, voice, speed):
        return np.zeros(2400, dtype=np.float32)


@pytest.fixture
def client():
    with TestClient(create_app(FakeEngine)) as client:
        yield client


def test_actual_runtime_imports_and_linguistic_assets():
    import torch
    from kokoro import KModel, KPipeline
    from misaki import espeak
    import spacy
    assert torch.version.cuda.startswith("13.")
    assert KModel and KPipeline
    assert spacy.load("en_core_web_sm")("Hello.")[0].text == "Hello"
    assert espeak.EspeakFallback(british=False)(SimpleNamespace(text="hello"))[0]
    subprocess.run(["lame", "--version"], check=True, capture_output=True)
    assert os.getuid() == 1000
    assert os.environ["HF_HUB_OFFLINE"] == "1"


def test_cpu_startup_refuses_fallback(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CPU fallback is disabled"):
        KokoroEngine()


def test_cuda_runtime_does_not_require_jit_compilers():
    from torch._native import registry
    assert os.environ["TORCH_PYTHON_NATIVE_USER_GRAPH_ORDER_FN"] == "runtime_policy.aten_cuda_only"
    assert all(not nodes for (_, key), nodes in registry._graphs.items() if key == "CUDA")


def test_english_pipeline_phonemizes_offline_without_speech_weights():
    from kokoro import KPipeline
    pipeline = KPipeline(lang_code="a", model=False, repo_id="hexgrad/Kokoro-82M")
    results = list(pipeline("Hello from Kokoro."))
    assert results and results[0].phonemes
    assert all(result.audio is None for result in results)


def test_pronunciation_overrides_are_global_and_case_insensitive():
    from kokoro import KPipeline
    for lang_code in ("a", "b"):
        pipeline = KPipeline(lang_code=lang_code, model=False,
                             repo_id="hexgrad/Kokoro-82M")
        apply_pronunciations(pipeline, {"Misaki": "mˈɪsɑki"})
        for text in ("Misaki", "misaki", "MISAKI"):
            results = list(pipeline(text))
            assert results and results[0].phonemes == "mˈɪsɑki", (lang_code, text, results)


def test_apply_pronunciations_sets_case_variants():
    fake = SimpleNamespace(g2p=SimpleNamespace(
        british=False, lexicon=SimpleNamespace(golds={})))
    apply_pronunciations(fake, {"Misaki": "mˈɪsɑki"})
    assert fake.g2p.lexicon.golds == {
        "Misaki": "mˈɪsɑki", "misaki": "mˈɪsɑki",
        "MISAKI": "mˈɪsɑki",
    }


def test_load_pronunciations(tmp_path):
    assert load_pronunciations(None) == {}
    assert load_pronunciations("") == {}
    path = tmp_path / "pronunciations.json"
    path.write_text(json.dumps({"Misaki": "mˈɪsɑki"}), encoding="utf-8")
    assert load_pronunciations(str(path)) == {"Misaki": "mˈɪsɑki"}
    with pytest.raises(RuntimeError, match="not found"):
        load_pronunciations(str(tmp_path / "missing.json"))
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Invalid pronunciations file"):
        load_pronunciations(str(path))
    path.write_text(json.dumps({"Misaki": ""}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Invalid phonemes"):
        load_pronunciations(str(path))
    path.write_text(json.dumps({"Misaki": 42}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Invalid phonemes"):
        load_pronunciations(str(path))


def test_official_kokoro_albert_forward_with_current_transformers():
    import torch
    from transformers import AlbertConfig
    from kokoro.modules import CustomAlbert
    config = AlbertConfig(
        vocab_size=32, embedding_size=8, hidden_size=16,
        num_hidden_layers=1, num_hidden_groups=1,
        num_attention_heads=2, intermediate_size=32,
    )
    model = CustomAlbert(config).eval()
    with torch.inference_mode():
        assert model(torch.tensor([[0, 1, 2]])).shape == (1, 3, 16)


def test_health_and_models(client):
    assert client.get("/ready").json()["status"] == "ready"
    assert client.get("/health").status_code == 200
    assert client.get("/v1/models").json()["data"][0]["id"] == "kokoro"


def test_unloaded_is_not_ready():
    with TestClient(create_app(FakeEngine)) as client:
        client.app.state.engine = None
        assert client.get("/ready").status_code == 503
        assert client.post("/v1/audio/speech", json={"input": "Hello"}).status_code == 503


@pytest.mark.parametrize("field,value", [
    ("input", ""), ("input", "  "), ("input", "x" * (MAX_INPUT_CHARS + 1)),
    ("speed", 0), ("speed", 4.1), ("model", "other"), ("voice", "../secret"),
    ("response_format", "flac"), ("unknown", "x"),
])
def test_validation(client, field, value):
    body = {"input": "Hello", field: value}
    assert client.post("/v1/audio/speech", json=body).status_code == 422


def test_missing_voice(client):
    response = client.post("/v1/audio/speech", json={"input": "Hello", "voice": "af_bella"})
    assert response.status_code == 400
    assert "af_heart" in response.text


def test_oversize_body(client):
    assert client.post("/v1/audio/speech", content=b"x" * (MAX_BODY_BYTES + 1)).status_code == 413


def test_chunked_oversize_body(client):
    def chunks():
        yield b"x" * MAX_BODY_BYTES
        yield b"x"
    assert client.post("/v1/audio/speech", content=chunks()).status_code == 413


@pytest.mark.parametrize("format,media", [
    ("wav", "audio/wav"), ("pcm", "audio/pcm"), ("mp3", "audio/mpeg"),
])
def test_audio_containers(client, format, media):
    response = client.post("/v1/audio/speech", json={
        "model": "kokoro", "input": "Hello", "voice": "af_heart",
        "response_format": format, "speed": 1,
    })
    assert response.status_code == 200
    assert response.headers["content-type"] == media
    assert response.content
    if format == "wav":
        with wave.open(BytesIO(response.content)) as wav:
            assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (24000, 1, 2)
    elif format == "pcm":
        assert len(response.content) == 4800
    else:
        assert response.content.startswith(b"ID3") or response.content.startswith(b"\xff")


def test_concurrency_rejected_and_lock_restored(client):
    client.app.state.lock.acquire()
    try:
        response = client.post("/v1/audio/speech", json={"input": "Hello"})
        assert response.status_code == 429
        assert response.headers["retry-after"] == "1"
    finally:
        client.app.state.lock.release()
    assert client.post("/v1/audio/speech", json={"input": "Hello"}).status_code == 200


def test_inference_error_releases_lock(client):
    def fail(*args):
        raise ValueError("Input did not produce speech.")
    client.app.state.engine.synthesize = fail
    assert client.post("/v1/audio/speech", json={"input": "Hello"}).status_code == 422
    assert not client.app.state.lock.locked()


def test_internal_error_is_sanitized(client):
    def fail(*args):
        raise RuntimeError("private internal details")
    client.app.state.engine.synthesize = fail
    response = client.post("/v1/audio/speech", json={"input": "Hello"})
    assert response.status_code == 500
    assert "private internal details" not in response.text
