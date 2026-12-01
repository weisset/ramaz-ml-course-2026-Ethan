"""FashionMNIST loading from raw IDX files (teacher-provided helper).

torchvision is intentionally NOT a dependency of this assignment: its wheels
pin tightly to a specific torch build, which breaks CPU-only installs. Instead
we read the same raw IDX files torchvision would download, using only the
standard library plus torch.

Run `download_fashion_mnist.py` once to fetch the data into ./data/. The
autograded tests never touch the network - they build tiny synthetic IDX files.
"""

from __future__ import annotations

import gzip
import struct
from pathlib import Path

import torch

DATA_DIR = Path(__file__).parent / "data"
TRAIN_IMAGES = "train-images-idx3-ubyte.gz"
TRAIN_LABELS = "train-labels-idx1-ubyte.gz"


def read_idx(path: str | Path) -> torch.Tensor:
    """Read a gzip-compressed IDX file into a uint8 tensor.

    IDX format: a 4-byte magic number whose low byte is the number of
    dimensions, then one big-endian int32 per dimension, then the raw
    unsigned-byte payload. Image files have 3 dimensions (N, rows, cols);
    label files have 1 dimension (N,).
    """
    with gzip.open(path, "rb") as f:
        magic = f.read(4)
        ndim = magic[3]
        dims = struct.unpack(f">{ndim}I", f.read(4 * ndim))
        payload = f.read()
    data = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
    return data.reshape(dims)


def load_raw_fashion_mnist(
    data_dir: str | Path = DATA_DIR,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (images, labels) for the FashionMNIST training set.

    images: uint8 tensor of shape (N, 28, 28); labels: uint8 tensor (N,).
    Raises FileNotFoundError with guidance if the raw files are missing.
    """
    data_dir = Path(data_dir)
    images_path = data_dir / TRAIN_IMAGES
    labels_path = data_dir / TRAIN_LABELS
    if not images_path.exists() or not labels_path.exists():
        raise FileNotFoundError(
            f"FashionMNIST files not found in {data_dir}. "
            "Run `uv run python download_fashion_mnist.py` first."
        )
    return read_idx(images_path), read_idx(labels_path)
