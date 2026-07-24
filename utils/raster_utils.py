"""Shared helpers for reading Sentinel-2 bands out of zips and building
false-colour composites. Used by preprocessing.py and the scripts/ tools.
"""

import zipfile
from pathlib import Path

import numpy as np


def find_inside(zf: zipfile.ZipFile, suffix: str) -> str:
    """Return the first zip-internal path whose filename ends with suffix."""
    for name in zf.namelist():
        if name.endswith(suffix):
            return name
    raise FileNotFoundError(f"No file ending with {suffix!r} in zip")


def vsizip(zip_path: Path, inner: str) -> str:
    """Build a GDAL /vsizip/ path for reading a file directly out of a zip."""
    return f"/vsizip/{zip_path}/{inner}"


def normalise_rgb(arr: np.ndarray) -> np.ndarray:
    """Clip to 2nd-98th percentile and scale to [0, 1] for display."""
    lo, hi = np.percentile(arr, 2), np.percentile(arr, 98)
    return np.clip((arr - lo) / (hi - lo + 1e-6), 0, 1)


def patch_to_rgb(patch: np.ndarray) -> np.ndarray:
    """(10, H, W) band stack -> false-colour RGB (NIR-Red-Green).

    Assumes the BANDS_10M ordering from preprocessing.py: B02, B03, B04, B08
    (so index 3 = B08, index 2 = B04, index 1 = B03).
    """
    b08, b04, b03 = patch[3], patch[2], patch[1]
    return np.stack(
        [normalise_rgb(b08), normalise_rgb(b04), normalise_rgb(b03)], axis=-1
    )
