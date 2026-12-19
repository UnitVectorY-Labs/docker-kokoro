"""Download only pinned assets to a host directory; not invoked by the image."""
import hashlib
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit
import urllib.request


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python3 download_assets.py /path/to/kokoro")
    manifest = json.loads(Path(__file__).with_name("assets.json").read_text())
    directory = Path(sys.argv[1]).resolve()
    for filename, expected in manifest["sha256"].items():
        path = (directory / filename).resolve()
        if not path.is_relative_to(directory):
            raise RuntimeError(f"Refusing path outside target directory: {filename}")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file() and digest(path) == expected:
            print(f"Verified {path}")
            continue
        url = (f"https://huggingface.co/{manifest['repository']}/resolve/"
               f"{manifest['revision']}/{filename}")
        parsed = urlsplit(url)
        if parsed.scheme != "https" or parsed.netloc != "huggingface.co":
            raise RuntimeError(f"Refusing unexpected download URL: {url}")
        temporary = path.with_suffix(path.suffix + ".download")
        try:
            # URL scheme and host are validated above against pinned assets.json metadata.
            # nosemgrep: python.lang.security.audit.dynamic-urllib-use-detected.dynamic-urllib-use-detected
            with urllib.request.urlopen(url, timeout=120) as source, temporary.open("wb") as target:
                while chunk := source.read(1024 * 1024):
                    target.write(chunk)
            if digest(temporary) != expected:
                raise RuntimeError(f"SHA256 mismatch: {filename}")
            temporary.replace(path)
            print(f"Downloaded and verified {path}")
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
