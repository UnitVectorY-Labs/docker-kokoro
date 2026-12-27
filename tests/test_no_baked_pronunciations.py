"""Guardrail: pronunciation overrides must stay host-mounted, never baked.

This repo is public. Deployers' pronunciation data (names, personal
lexicons) belongs only in the external, read-only file pointed at by
PRONUNCIATIONS_FILE — never in this tree, and never as an image default.
These tests fail CI if that boundary is crossed.
"""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_no_pronunciations_file_in_tree():
    offenders = [
        str(p.relative_to(REPO_ROOT))
        for p in REPO_ROOT.rglob("*")
        if p.is_file() and p.name == "pronunciations.json"
        and ".git" not in p.parts
    ]
    assert offenders == [], (
        "pronunciations.json must be host-mounted only, never committed: "
        + ", ".join(offenders)
    )


def test_no_pronunciations_default_baked_in_dockerfile():
    # The image test stage copies only server.py/runtime_policy.py/tests,
    # so Dockerfile may be absent there; check it when it is present.
    dockerfile_path = REPO_ROOT / "Dockerfile"
    if not dockerfile_path.is_file():
        return
    dockerfile = dockerfile_path.read_text(encoding="utf-8")
    assert "PRONUNCIATIONS_FILE" not in dockerfile, (
        "Dockerfile must not bake a PRONUNCIATIONS_FILE default; "
        "deployers set it per-container from a host mount"
    )


def test_server_reads_pronunciations_only_from_env():
    server = (REPO_ROOT / "server.py").read_text(encoding="utf-8")
    assert 'os.environ.get("PRONUNCIATIONS_FILE")' in server
    assert '"/pronunciations.json"' not in server
