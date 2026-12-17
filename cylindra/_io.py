from __future__ import annotations

from pathlib import Path
from typing import Any

import impy as ip

_HALVES_SEP = ";"


def lazy_imread(path, chunks: Any = "auto") -> ip.LazyImgArray:
    """Lazily read an image.

    If `path` is a pair of half tomograms (see `join_half_paths`), the sum of them is
    returned, as in `CylTomogram.imread_halves`.
    """
    if (halves := split_half_paths(path)) is not None:
        img1, img2 = (ip.lazy.imread(p, chunks=chunks).as_float() for p in halves)
        return img1 + img2
    return ip.lazy.imread(path, chunks=chunks)


def lazy_imread_float(
    path, chunks: Any = "auto", invert: bool = False
) -> ip.LazyImgArray:
    """Lazily read an image as a float image, and invert the intensities if needed."""
    # must be converted before the inversion, otherwise unsigned integers overflow
    img = lazy_imread(path, chunks=chunks).as_float()
    return -img if invert else img


def join_half_paths(path1: str | Path, path2: str | Path) -> Path:
    """Join the paths of two half tomograms, in the same format as `open_image`."""
    return Path(f"{Path(path1).as_posix()}{_HALVES_SEP}{Path(path2).as_posix()}")


def split_half_paths(path: str | Path) -> tuple[Path, Path] | None:
    """Split the path joined by `join_half_paths`, or None if it is a single path."""
    path1, sep, path2 = str(path).partition(_HALVES_SEP)
    return (Path(path1), Path(path2)) if sep else None


def read_header(path):
    return ip.read_header(path)
