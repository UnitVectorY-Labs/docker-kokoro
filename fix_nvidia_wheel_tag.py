"""Repair NVIDIA's SBSA metadata typo, only after verifying AArch64 ELF.

Adapted from UnitVectorY-Labs/docker-fish-speech (MIT, see NOTICE).
No library binaries or dependency constraints are changed.
"""
import base64
import csv
import hashlib
import importlib.metadata
import io
import platform


def main():
    if platform.machine() != "aarch64":
        return
    distribution = importlib.metadata.distribution("nvidia-cusparselt-cu13")
    wheel_file, = [f for f in distribution.files if str(f).endswith(".dist-info/WHEEL")]
    wheel = distribution.locate_file(wheel_file)
    text = wheel.read_text()
    if "manylinux2014_sbsa" not in text:
        return
    binaries = [distribution.locate_file(f) for f in distribution.files if ".so" in f.name]
    if not binaries:
        raise RuntimeError("No cuSPARSELt shared libraries to verify")
    for binary in binaries:
        with binary.open("rb") as stream:
            header = stream.read(20)
        if header[:6] != b"\x7fELF\x02\x01" or int.from_bytes(header[18:20], "little") != 183:
            raise RuntimeError(f"Refusing metadata correction: not an AArch64 ELF: {binary}")
    data = text.replace("manylinux2014_sbsa", "manylinux2014_aarch64").encode()
    wheel.write_bytes(data)
    record_file, = [f for f in distribution.files if str(f).endswith(".dist-info/RECORD")]
    record = distribution.locate_file(record_file)
    rows = list(csv.reader(io.StringIO(record.read_text())))
    for row in rows:
        if row[0] == str(wheel_file):
            row[1] = "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
            row[2] = str(len(data))
    with record.open("w", newline="") as stream:
        csv.writer(stream).writerows(rows)
    print("Corrected NVIDIA cuSPARSELt internal wheel tag after ARM64 ELF verification")


if __name__ == "__main__":
    main()
