"""Download the UCI optical-recognition-of-handwritten-digits dataset (8x8 images).

Files are verified against pinned SHA-256 checksums; a mismatch deletes the file
and exits non-zero. Already-present files with a correct checksum are skipped.
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

BASE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/"
FILES = {
    "optdigits.tra": "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd",
    "optdigits.tes": "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8",
}
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    DATA_DIR.mkdir(exist_ok=True)
    for name, expected in FILES.items():
        path = DATA_DIR / name
        if path.exists() and sha256(path) == expected:
            print(f"ok      {name} (cached)")
            continue
        print(f"fetch   {BASE_URL + name}")
        with urllib.request.urlopen(BASE_URL + name, timeout=60) as response:
            path.write_bytes(response.read())
        actual = sha256(path)
        if actual != expected:
            path.unlink()
            print(f"FAILED  {name}: sha256 {actual} != expected {expected}", file=sys.stderr)
            return 1
        print(f"ok      {name} sha256={actual[:16]}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
