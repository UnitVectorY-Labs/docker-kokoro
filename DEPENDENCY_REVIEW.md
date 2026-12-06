# Initial dependency and Dependabot review

Reviewed 2026-12-06 against published PyPI metadata and the open Dependabot PRs.

- **PR #1, Python 3.15:** cannot apply. Both published `kokoro==0.9.4`
  (`>=3.10,<3.13`) and `misaki==0.9.4` (`>=3.8,<3.13`) reject it.
  Initial Actions run 47693499893 demonstrated the same resolver rejection
  on Python 3.13. Use maintained Python **3.12**, not `--ignore-requires-python`
  or an unreviewed inference fork. Upstream Git main's relaxed constraint is
  not the published wheel's constraint. Reconsider when upstream publishes
  compatible releases. Dependabot remains enabled for base-image updates.
- **PR #2, NumPy 2.5.4:** applied the newer patch **2.5.5**, which supports
  Python >=3.12. Native runtime imports, spaCy phonemization, PyTorch/Numpy
  conversion and all audio formats are checked in image CI for ABI regressions.
- **Transformers security alerts #1–#5:** replaced the initial template-era
  4.57.3 pin with **5.26.0** and updated huggingface-hub to **2.6.0**.
  The old alerts concern Trainer, remote/custom model loading or saving chat
  templates, none exposed by this wrapper; nevertheless an old vulnerable
  version is not retained. CI includes official Kokoro `CustomAlbert` forward
  execution with a tiny random CPU configuration to catch API incompatibility.
- **spacy-curated-transformers 2.x:** not compatible with spaCy 3's dependency
  graph. Current 2.1.2 requires `thinc>=9.0.0.dev4,<9.2.0`, while spaCy 3.8.18
  requires `thinc>=8.3.12,<8.4.0`. Retain 0.3.1, the latest published pre-2.x
  release. There is no Dependabot ignore rule: review future proposals with
  upstream spaCy/Misaki compatibility. The English pipeline uses the small
  non-transformer POS model, but the official Misaki English extra declares
  this package; it is not removed behind pip's dependency resolver.
- Other direct runtime and test requirements use explicit current published
  pins. PyTorch is pinned on the official CUDA 13 index, separately constrained
  during the rest of installation so pip cannot silently replace it.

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
