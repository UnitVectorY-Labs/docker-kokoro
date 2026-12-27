"""Offline, CUDA-only Kokoro speech API. No authentication: internal networks only."""
from contextlib import asynccontextmanager
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import threading
from typing import Literal
import wave

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

SAMPLE_RATE = 24000
MAX_INPUT_CHARS = 2000
MAX_BODY_BYTES = 32768
MAX_AUDIO_SECONDS = 300
VOICE_PATTERN = re.compile(r"[ab][fm]_[a-z0-9]+")
WORD_PATTERN = re.compile(r"[A-Za-z][A-Za-z'\-]*")
logger = logging.getLogger(__name__)


def load_pronunciations(path):
    """Load optional global pronunciation overrides from a JSON file.

    Format: a JSON object mapping a word to its Kokoro phonemes, e.g.
    ``{"Misaki": "mˈɪsɑki"}``. The file is host-mounted and read at startup
    only; it is not part of the image. An unset/empty path means no
    overrides. A set-but-unreadable or malformed file fails startup so a
    misconfiguration cannot silently fall back to espeak.
    """
    if not path:
        return {}
    source = Path(path)
    if not source.is_file():
        raise RuntimeError(f"Pronunciations file not found: {path}")
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Invalid pronunciations file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"Pronunciations file {path} must contain a JSON object")
    overrides = {}
    for word, phonemes in data.items():
        if not isinstance(word, str) or not WORD_PATTERN.fullmatch(word):
            raise RuntimeError(f"Invalid pronunciation word in {path}: {word!r}")
        if not isinstance(phonemes, str) or not phonemes.strip():
            raise RuntimeError(f"Invalid phonemes for {word!r} in {path}")
        overrides[word] = phonemes
    return overrides


def apply_pronunciations(pipeline, overrides):
    """Inject overrides into a KPipeline's Misaki gold lexicon.

    Golds are consulted before silvers and the espeak fallback, so this
    makes the override global for every request through that pipeline.
    ``Lexicon.grow_dictionary`` normally adds case variants at load time;
    direct assignment bypasses that, so set lower/Title/upper forms.
    Entries using characters outside the pipeline's US/GB vocabulary are
    skipped for that pipeline with a warning rather than corrupting
    phoneme tokenization.
    """
    if not overrides:
        return
    try:
        from misaki import en
        vocab = en.GB_VOCAB if pipeline.g2p.british else en.US_VOCAB
    except Exception:  # pragma: no cover - misaki is a hard dependency
        vocab = None
    golds = pipeline.g2p.lexicon.golds
    for word, phonemes in overrides.items():
        if vocab is not None and any(char not in vocab for char in phonemes):
            logger.warning("Skipping pronunciation %r: phonemes %r outside %s vocabulary",
                          word, phonemes, "GB" if pipeline.g2p.british else "US")
            continue
        for variant in {word, word.lower(), word.capitalize(), word.upper()}:
            golds[variant] = phonemes


class SpeechRequest(BaseModel):
    model_config = {"extra": "forbid", "str_strip_whitespace": True}
    model: Literal["kokoro"] = "kokoro"
    input: str = Field(min_length=1, max_length=MAX_INPUT_CHARS)
    voice: str = Field(default="af_heart", pattern=r"^[ab][fm]_[a-z0-9]+$", max_length=64)
    response_format: Literal["wav", "mp3", "pcm"] = "mp3"
    speed: float = Field(default=1.0, ge=0.25, le=4.0, allow_inf_nan=False)


def encode_audio(audio, response_format):
    import numpy as np

    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
    if response_format == "pcm":
        return pcm, "audio/pcm"
    if response_format == "wav":
        output = BytesIO()
        with wave.open(output, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(SAMPLE_RATE)
            wav.writeframes(pcm)
        return output.getvalue(), "audio/wav"
    result = subprocess.run(
        ["lame", "--silent", "-r", "-s", f"{SAMPLE_RATE / 1000:g}",
         "-m", "m", "--signed", "--little-endian", "--bitwidth", "16",
         "--cbr", "-b", "128", "-", "-"],
        input=pcm, capture_output=True, check=True, timeout=60,
    )
    return result.stdout, "audio/mpeg"


class KokoroEngine:
    def __init__(self):
        import torch
        from kokoro import KModel, KPipeline

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required; CPU fallback is disabled. Use --gpus all and a CUDA 13 compatible driver.")
        directory = Path(os.environ.get("MODEL_DIR", "/models/kokoro"))
        for name in ("config.json", "kokoro-v1_0.pth", "voices/af_heart.pt"):
            if not (directory / name).is_file():
                raise RuntimeError(f"Missing read-only model asset: {directory / name}")
        self.model = KModel(
            repo_id="hexgrad/Kokoro-82M", config=str(directory / "config.json"),
            model=str(directory / "kokoro-v1_0.pth"),
        ).to("cuda").eval()
        pronunciations = load_pronunciations(os.environ.get("PRONUNCIATIONS_FILE"))
        if pronunciations:
            logger.info("Loaded %d pronunciation override(s) from %s",
                        len(pronunciations), os.environ.get("PRONUNCIATIONS_FILE"))
        self.pipelines = {}
        self.voices = {}
        for path in sorted((directory / "voices").glob("*.pt")):
            voice = path.stem
            if not VOICE_PATTERN.fullmatch(voice):
                continue
            if voice[0] not in self.pipelines:
                pipeline = KPipeline(
                    lang_code=voice[0], repo_id="hexgrad/Kokoro-82M",
                    model=self.model, device="cuda",
                )
                apply_pronunciations(pipeline, pronunciations)
                if voice[0] in "ab" and getattr(pipeline.g2p, "fallback", None) is None:
                    raise RuntimeError(
                        "Misaki espeak fallback unavailable for "
                        f"lang_code={voice[0]}; out-of-dictionary words "
                        "would be silently dropped. Check that /tmp is "
                        "mounted exec (phonemizer loads libespeak-ng.so "
                        "from a tempfile there)."
                    )
                self.pipelines[voice[0]] = pipeline
            # Upstream voice embeddings are .pt tensors verified by SHA256 on the host;
            # weights_only=True restricts deserialization to safe tensor types.
            # nosemgrep: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch
            self.voices[voice] = torch.load(path, map_location="cpu", weights_only=True)
        # Readiness proves a real CUDA synthesis, not merely that weights opened.
        self.synthesize("Ready.", "af_heart", 1.0)
        torch.cuda.synchronize()
        logger.info("CUDA model ready: device=%s torch=%s CUDA=%s voices=%s",
                    torch.cuda.get_device_name(), torch.__version__, torch.version.cuda,
                    sorted(self.voices))

    def synthesize(self, text, voice, speed):
        import numpy as np
        import torch

        chunks = []
        total = 0
        with torch.inference_mode():
            for result in self.pipelines[voice[0]](
                text, voice=self.voices[voice], speed=speed
            ):
                if result.audio is None:
                    continue
                chunk = result.audio.detach().cpu().numpy().reshape(-1)
                total += len(chunk)
                if total > SAMPLE_RATE * MAX_AUDIO_SECONDS:
                    raise ValueError("Generated audio exceeds 300 seconds; shorten input or increase speed.")
                chunks.append(chunk)
        if not chunks:
            raise ValueError("Input did not produce speech.")
        return np.concatenate(chunks)


class BodyLimit:
    """Bound actual bytes, including chunked requests, before JSON parsing."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        messages = []
        length = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            length += len(message.get("body", b""))
            if length > MAX_BODY_BYTES:
                return await Response(
                    '{"detail":"Request body exceeds 32768 bytes"}',
                    status_code=413, media_type="application/json",
                )(scope, receive, send)
            messages.append(message)
            if not message.get("more_body", False):
                break

        async def replay():
            if messages:
                return messages.pop(0)
            return await receive()
        await self.app(scope, replay, send)


def create_app(engine_factory=KokoroEngine):
    @asynccontextmanager
    async def lifespan(app):
        app.state.engine = engine_factory()
        yield
        app.state.engine = None

    app = FastAPI(title="Kokoro CUDA speech API", lifespan=lifespan)
    app.state.engine = None
    app.state.lock = threading.Lock()
    app.add_middleware(BodyLimit)

    @app.get("/ready")
    @app.get("/health")
    def ready():
        if app.state.engine is None:
            raise HTTPException(503, "Model is not loaded")
        return {"status": "ready", "model": "kokoro", "device": "cuda",
                "voices": sorted(app.state.engine.voices)}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [
            {"id": "kokoro", "object": "model", "created": 0, "owned_by": "hexgrad"}
        ]}

    @app.post("/v1/audio/speech")
    def speech(body: SpeechRequest):
        engine = app.state.engine
        if engine is None:
            raise HTTPException(503, "Model is not loaded")
        if body.voice not in engine.voices:
            raise HTTPException(400, f"Voice not mounted. Available voices: {', '.join(sorted(engine.voices))}")
        if not app.state.lock.acquire(blocking=False):
            raise HTTPException(429, "One synthesis is already running; retry later",
                                headers={"Retry-After": "1"})
        try:
            audio = engine.synthesize(body.input, body.voice, body.speed)
            content, media_type = encode_audio(audio, body.response_format)
            return Response(content, media_type=media_type)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception:
            logger.exception("Speech synthesis failed")
            raise HTTPException(500, "Speech synthesis failed; inspect server logs") from None
        finally:
            app.state.lock.release()

    return app


app = create_app()
