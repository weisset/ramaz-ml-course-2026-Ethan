"""Download the FashionMNIST training files (teacher-provided).

Run once before the analysis section of analysis.py:

    uv run python download_fashion_mnist.py

Fetches the two raw IDX files (training images + labels, ~26 MB total) into
data/. These are the same files torchvision would download; we fetch them
directly so the assignment does not depend on torchvision. The autograded
tests never use these files - they build tiny synthetic IDX files.
"""

from __future__ import annotations

import gzip
import tempfile
import urllib.request
import zlib
from pathlib import Path

BASE_URL = "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/"
FILES = ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz")
DATA_DIR = Path(__file__).parent / "data"


def _complete_gzip(path: Path) -> bool:
    """Read to the end so gzip checks its payload length and checksum."""
    try:
        with gzip.open(path, "rb") as archive:
            if not archive.read(1):
                return False
            while archive.read(1024 * 1024):
                pass
    except (OSError, EOFError, zlib.error):
        return False
    return True


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    for name in FILES:
        out = DATA_DIR / name
        if out.exists() and _complete_gzip(out):
            print(f"{out} already exists - skipping.")
            continue
        url = BASE_URL + name
        print(f"Downloading {url}")
        with tempfile.NamedTemporaryFile(
            prefix=f".{name}.", suffix=".part", dir=DATA_DIR, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
        try:
            urllib.request.urlretrieve(url, temporary_path)
            if not _complete_gzip(temporary_path):
                raise ValueError(f"Downloaded file is not a complete gzip archive: {name}")
            temporary_path.replace(out)
        finally:
            temporary_path.unlink(missing_ok=True)
        print(f"  wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    print("Done. You can now run:  uv run python analysis.py")


if __name__ == "__main__":
    main()
