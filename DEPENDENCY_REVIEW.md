# Dependency and security review

Last reviewed 2026-12-18 against published PyPI metadata, OSV advisories, Debian Trixie security updates, and Dependabot PRs.

## Python version compatibility (PR #1, PR #4)

- **PR #1 (Python 3.15) and PR #4 (Python 3.13):** cannot apply with published
  releases. Both published `kokoro==0.9.4` (`>=3.10,<3.13`) and
  `misaki==0.9.4` (`>=3.8,<3.13`) reject Python 3.13+. Although upstream
  `hexgrad/kokoro` (`dfb907a02b`) and `hexgrad/misaki` (`fba1236595`) relaxed
  `requires-python` to `<3.14` on `main` in August 2025, neither repository has
  published a PyPI release since `0.9.4` (see upstream `hexgrad/kokoro#408`).
- Retain maintained **Python 3.12** (`python:3.12-slim-trixie`, upstream
  security support through October 2028) rather than `--ignore-requires-python`
  or unreleased upstream `main` commits (which also add a HuggingFace-downloading
  fallback and a runtime `pip` dependency in `misaki`).
- `.github/dependabot.yml` ignores `python >= 3.13` for the `docker` ecosystem
  so Dependabot stops opening broken 3.13+/3.15+ PRs; revisit if upstream
  publishes compatible `kokoro` and `misaki` PyPI releases.

## Vulnerability and attack-surface hardening (2026-12-18)

- **PyTorch CUDA index stale transitive wheels (`filelock`, `setuptools`):**
  Installing `requirements-torch.txt` exclusively from
  `https://download.pytorch.org/whl/cu130` previously pulled outdated mirrored
  wheels (`filelock==4.2.4` with 30 CVEs and `setuptools==78.1.0` with 3 CVEs).
  The builder stage now upgrades `filelock`, `setuptools`, `MarkupSafe`, and
  `jinja2` from PyPI under `torch-constraints.txt` immediately after installing
  PyTorch so `torch` stays pinned to CUDA 13 while pure-Python dependencies
  receive current security fixes.
- **Runtime `pip` removal:** `python:3.12-slim-trixie` ships `pip==25.0.1`
  (6 CVEs) in both `site-packages` and `ensurepip/_bundled`. The builder
  upgrades `pip` before installing dependencies, runs `pip check`, then removes
  `pip` from `/opt/venv`. The runtime stage removes `pip` and `ensurepip` from
  `/usr/local/lib/python3.12`, since the offline serving container never
  installs packages at runtime.
- **Debian OS patches and minimal runtime packages:** The runtime stage now
  runs `apt-get upgrade -y` so Debian Trixie security updates (`libc6`,
  `openssl`, `libssl3t64`, `libzstd1`, `passwd`, etc.) apply even between
  base-image rebuilds. MP3 encoding moved from `ffmpeg` to standalone `lame`
  (the same `libmp3lame` encoder), and redundant Debian `espeak-ng` was dropped
  because `misaki` loads the bundled library from `espeakng-loader`. Together
  these cut added Debian packages from 208 down to 11 (removing X11, Mesa,
  OpenGL, Wayland, PulseAudio, ALSA, SDL2, librsvg, video codecs, etc.).
- **Direct Python dependencies:** Updated `transformers` (`5.27.1`),
  `huggingface-hub` (`2.8.0`), `spacy` (`3.8.21`), `fastapi` (`0.168.3`), and
  `uvicorn` (`0.58.0`).
- **spacy-curated-transformers 2.x:** Remains incompatible with spaCy 3's
  dependency graph (`2.1.2` requires `thinc>=9.0.0.dev4,<9.2.0`, while spaCy
  `3.8.x` requires `thinc>=8.3.12,<8.4.0`). Retain `0.3.1`.
- **Static analysis & Dependabot hygiene:** Added `semgrep.yml` and
  `zizmor.yml` workflows and 7-day Dependabot cooldowns across all ecosystems.

Transitive packages are resolved by pip and validated with `pip check`; they
are not represented as a fully reproducible lockfile. Weekly uncached builds
pick up OS/transitive patches, while direct dependencies change through review.
Images are consumed by digest to make deployed artifacts reproducible.
CPU CI is not a CUDA or speech-quality validation.

## NVIDIA ARM64 wheel metadata

Native ARM64 run 47693776907 reached successful dependency installation, then
`pip check` rejected `nvidia-cusparselt-cu13==0.8.1` as unsupported. As in the
Fish Speech template, the wheel filename is `manylinux2014_aarch64` but its
internal WHEEL metadata says `manylinux2014_sbsa`. A narrow build-time helper
verifies every shipped shared library is ELF64 little-endian AArch64 before
correcting that tag and its RECORD digest. No binaries or dependency
constraints change, no platform checks are skipped, and `pip check` still runs.
Future correctly tagged releases pass through unchanged.
