# docker-kokoro

GPU-first, offline Kokoro-82M speech serving on native Linux ARM64 and AMD64.
Official [`hexgrad/kokoro`](https://github.com/hexgrad/kokoro) `KModel`/`KPipeline`,
PyTorch CUDA 13 wheels, and a small OpenAI-compatible FastAPI wrapper.
No Gradio, model fork, authentication, or silent CPU fallback.
Python 3.12 matches the published Kokoro wheel's Python constraint. Current
Transformers 5 is checked with an official Kokoro ALBERT forward-pass CPU test.

## Image and validation

`ghcr.io/unitvectory-labs/docker-kokoro:current` is multi-platform.
`current-arm64` and `current-amd64` select an architecture. Pin production use
to a registry digest, not `current`.

Every Actions run publishes unique
`sha-<source-sha>-run-<run-id>-<attempt>-<arch>` tags plus a combined
`sha-<source-sha>-run-<run-id>-<attempt>` manifest. These tags are never reused
by the workflow. Version tags (`v*`) publish once, without moving `current`;
main branch builds move `current`. Digests are the truly content-addressed
immutable references. Build job summaries record architecture digests.

All image assembly and testing happens in GitHub Actions. Native
`ubuntu-24.04-arm` / `ubuntu-24.04` runners execute tests inside the final
nonroot runtime, checking official inference imports, CUDA wheel packaging,
English linguistic assets, espeak, audio encoding and mocked API behavior.
**These runners do not validate CUDA execution or real speech quality.**
Startup on a GPU requires CUDA and performs real warm-up synthesis before
opening the HTTP listener. CUDA 13 wheels are selected for modern NVIDIA
hardware including GB10; GB10 execution and memory use must be measured on
the target host. There is no image-local model download.

Like the GB10-tested docker-breeze-tts template, the image sets
`TORCH_PYTHON_NATIVE_USER_GRAPH_ORDER_FN=runtime_policy.aten_cuda_only` to
retain precompiled ATen CUDA kernels instead of optional Python-native JIT
overrides that require a runtime compiler. This is not CPU fallback.

## External assets

Download on the host using Python 3.11+ (standard library only):

```sh
python3 download_assets.py /srv/tts-models/kokoro
```

The downloader uses `assets.json`, pins the upstream revision
`f3ff3571791e39611d31c381e3a41a3af07b4987`, and verifies SHA256 before atomic
replacement. Minimum layout (approximately 328 MB decimal):

```text
/srv/tts-models/kokoro/
├── config.json
├── kokoro-v1_0.pth
└── voices/
    └── af_heart.pt
```

See `assets.json` for the exact checksums. Extra official American/British
English voice files (`af_*`, `am_*`, `bf_*`, `bm_*`) may be downloaded from
that same revision to `voices/`. Only mounted voices are accepted. Verify
their upstream checksums separately. Voice blending, arbitrary voice paths,
other languages and streaming are intentionally not exposed.

The image includes the small MIT-licensed spaCy English POS model as a
linguistic dependency; **no Kokoro speech weights or voice packs** are baked
in. English Misaki uses local dictionaries plus espeak fallback, not
remote G2P downloads. Hugging Face and Transformers offline mode is enabled.

## Runtime contract

- UID/GID: `1000:1000`; no root required.
- Port: **8080**, binds `0.0.0.0`; no host port publishing is required.
- Read-only bind mount: host asset directory → `/models/kokoro`.
- Required writable space: `/tmp` (cache and temporary space). A tmpfs works.
  No persistent writable cache or writable model mount is required.
- Environment: `MODEL_DIR=/models/kokoro` is the only required application
  setting. `PRONUNCIATIONS_FILE` optionally points at a read-only host-mounted
  JSON file of pronunciation overrides (see below); no overrides are baked
  into the image. CUDA visibility defaults to all GPUs. Image sets
  `NVIDIA_DRIVER_CAPABILITIES=compute,utility`, `HF_HUB_OFFLINE=1`,
  `TRANSFORMERS_OFFLINE=1`, `HF_HOME=/tmp/huggingface`,
  `XDG_CACHE_HOME=/tmp/cache`, `NUMBA_CACHE_DIR=/tmp/numba`.
- Entrypoint: `/usr/bin/tini --`; default command:
  `python -m uvicorn server:app --host 0.0.0.0 --port 8080 --workers 1 --limit-concurrency 16 --timeout-keep-alive 5`.
  Keep **one worker**: extra workers duplicate GPU weights and bypass the
  process-local one-synthesis limit.
- `GET /ready` and `/health`: 200 only after model, voices and real GPU
  warm-up succeed. Failure during startup exits; there is no fake ready state.
- `GET /v1/models`: advertises **`kokoro`**.
- **No authentication**: place on a trusted internal network/proxy.

Example (replace the image with a pinned digest):

```sh
docker run --rm --gpus all --network tts-backend --name kokoro \
  --read-only --tmpfs /tmp:rw,nosuid,nodev,size=512m \
  -v /srv/tts-models/kokoro:/models/kokoro:ro \
  ghcr.io/unitvectory-labs/docker-kokoro:current
```

Use an existing private Docker network. No `-p` mapping is needed. For
llama-swap, send `model: kokoro` (for example via `useModelName: kokoro`) and
use `/ready` for health checks.

## Speech API

```sh
curl --fail-with-body http://kokoro:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Hello from Kokoro.","voice":"af_heart","response_format":"wav","speed":1.0}' \
  -o speech.wav
```

Accepted JSON fields only:

| Field | Contract |
|---|---|
| `model` | `kokoro` (default) |
| `input` | Required, 1–2,000 characters after stripping outer whitespace |
| `voice` | Mounted English voice ID, default `af_heart`; no paths/blends |
| `response_format` | `wav`, `mp3` (default), or `pcm` |
| `speed` | Finite number, 0.25–4.0; default 1 |

Audio is mono, 24 kHz. WAV/PCM are signed 16-bit little-endian; PCM has no
header. MP3 is 128 kbps. Generated audio is buffered, capped at 300 seconds.
Body size is capped at 32,768 bytes, including chunked requests. One synthesis
runs at a time; concurrent synthesis returns 429 with `Retry-After: 1`.
The HTTP server also caps concurrent connections/tasks at 16 (503 when
saturated). Invalid JSON/fields return 422, missing voice 400, body too large
413, unloaded model 503, inference errors 500 (details in server logs).
Unknown fields, including streaming/instructions, are rejected.

## Pronunciation overrides

> **Do not commit pronunciation data to this repository.** This is a public
> repo: overrides — names, personal pronunciations, or any deployer's
> private lexicon — must live only in the host-mounted external file
> described below, never in `server.py`, tests, docs, or a committed
> `pronunciations.json`. `pronunciations.json` is git-ignored, and
> `tests/test_no_baked_pronunciations.py` fails CI if one appears in the
> tree or if a default `PRONUNCIATIONS_FILE` is baked into the image.
> Examples in this repo use only generic words (e.g. `Misaki`).

Words missing from Misaki's dictionaries (commonly proper names) fall back to
espeak-ng, which often mispronounces them. To fix such a word for **every**
request without changing the request text, mount a read-only JSON file and
set `PRONUNCIATIONS_FILE` to its container path. Overrides are injected into
Misaki's gold lexicon for each English pipeline (`a`/US and `b`/GB) at
startup, so they take precedence over silvers and the espeak fallback.
They are read once at startup; restart the container to pick up edits.

```json
{ "Misaki": "mˈɪsɑki" }
```

Use Kokoro's phoneme alphabet (stress mark `ˈ` before the stressed vowel),
not standard IPA. Entries outside a pipeline's US/GB vocabulary are skipped
for that pipeline with a startup warning. A set-but-missing or malformed file
fails startup. For one-off fixes, the per-request inline form
`[Misaki](/mˈɪsɑki/)` in `input` also works and needs no restart.

```sh
docker run --rm --gpus all --network tts-backend --name kokoro \
  --read-only --tmpfs /tmp:rw,nosuid,nodev,size=512m \
  -e MODEL_DIR=/models/kokoro -e PRONUNCIATIONS_FILE=/pronunciations.json \
  -v /srv/tts-models/kokoro:/models/kokoro:ro \
  -v /srv/tts-models/kokoro/pronunciations.json:/pronunciations.json:ro \
  ghcr.io/unitvectory-labs/docker-kokoro:current
```

**Memory planning is provisional:** 82M FP32 parameters are about 0.31 GiB,
but CUDA context, libraries, temporary tensors and CPU linguistic processing
dominate overhead. Start with a **4 GiB RAM allowance**, not a measured limit
or guarantee. Measure isolated physical host memory, post-inference and peak
usage before production capacity decisions, especially on unified-memory
hardware. Maximum input/slow speed and sustained loads remain unmeasured.

## Maintenance

- Weekly Sunday rebuild at 03:17 UTC (fresh base/OS/transitive package layers).
- `workflow_dispatch`, main pushes, `v*` tags and PR builds.
- PRs run the same native packaging/tests but never log in or publish.
- SHA-pinned Actions; checkout does not persist credentials; package write
  permission is scoped to publishing jobs.
- Dependabot opens weekly PRs for GitHub Actions, Docker and all pinned
  Python runtime/test requirements, including the CUDA wheel index.
- The spaCy 3-compatible curated-transformers line is deliberately held below
  its incompatible 2.x line. Review inference dependency PRs together.
- Review upstream model revision/checksums manually; weekly builds do not
  silently change model assets.

The wrapper is Apache-2.0. Official Kokoro/Misaki source and external
Kokoro-82M weights declare Apache-2.0. See `LICENSE`, `NOTICE` and installed
package/Debian copyright metadata for component licenses; the aggregate
container also includes GPL espeak-ng and LGPL LAME components.
