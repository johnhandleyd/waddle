import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np
from tqdm import tqdm

logger = logging.getLogger(__name__)

N_BANDS = 10


def get_stats(
    rows: List[dict], patches_dir: Path, cache_path: Path
) -> Tuple[np.ndarray, np.ndarray]:
    """Return cached per-channel mean/std, computing and caching them if missing."""
    if cache_path.exists():
        return load_stats(cache_path)
    mean, std = normalise(rows, patches_dir)
    save_stats(cache_path, mean, std)
    return mean, std


def normalise(rows: List[dict], patches_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Two-pass pixel-level computation of per-channel mean and std over saved patches."""
    n = len(rows)

    mean = np.zeros(N_BANDS, dtype=np.float64)
    for row in tqdm(rows, desc="Pass 1/2 - mean", unit="patch"):
        patch = np.load(patches_dir / row["filename"]).astype(
            np.float64
        )  # (10, 256, 256)
        mean += patch.mean(axis=(1, 2))
    mean /= n

    var = np.zeros(N_BANDS, dtype=np.float64)
    for row in tqdm(rows, desc="Pass 2/2 - std ", unit="patch"):
        patch = np.load(patches_dir / row["filename"]).astype(np.float64)
        var += ((patch - mean[:, None, None]) ** 2).mean(axis=(1, 2))
    var /= n

    return mean.astype(np.float32), np.sqrt(var).astype(np.float32)


def save_stats(path: Path, mean: np.ndarray, std: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, mean=mean, std=std)
    logger.info("Saved normalisation stats -> %s", path)


def load_stats(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    data = np.load(path)
    return data["mean"], data["std"]
