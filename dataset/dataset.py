import csv
import logging
from pathlib import Path
from typing import List

import numpy as np
import torch
from torch.utils.data import Dataset
from utils.stats import get_stats

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent / "data"
PATCHES_DIR = DATA_DIR / "patches"
MANIFEST_PATH = DATA_DIR / "manifest.csv"
STATS_PATH = DATA_DIR / "cache" / "stats.npz"


class SeaIceDataset(Dataset):
    """Sea ice concentration regression dataset.

    Each sample is a (10, 256, 256) Sentinel-2 patch, per-channel normalised,
    paired with a sea ice concentration label scaled from 0-100% to 0-1.
    """

    def __init__(
        self, manifest_path: Path = MANIFEST_PATH, patches_dir: Path = PATCHES_DIR
    ):
        self.patches_dir = patches_dir
        self.rows: List[dict] = []

        with open(manifest_path, newline="") as f:
            for row in csv.DictReader(f):
                self.rows.append(row)
        logger.info("Loaded manifest: %d patches", len(self.rows))

        self.mean, self.std = get_stats(self.rows, self.patches_dir, STATS_PATH)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        patch = np.load(self.patches_dir / row["filename"]).astype(
            np.float32
        )  # (10, 256, 256)
        patch_tensor = torch.from_numpy(patch)

        mean = torch.tensor(self.mean, dtype=torch.float32).view(-1, 1, 1)
        std = torch.tensor(self.std, dtype=torch.float32).view(-1, 1, 1)
        patch_tensor = (patch_tensor - mean) / std

        label = (
            float(row["label"]) / 100.0
        )  # 0-100% -> 0-1, keeps the target near unit scale
        label_tensor = torch.tensor(label, dtype=torch.float32)

        return patch_tensor, label_tensor
