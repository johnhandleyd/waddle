import os
import numpy as np
import rasterio
from tqdm import tqdm

from dataset.models import Image
from typing import Tuple


def get_stats(dataset, path):
    """
    If they exist, return the already saved mean and std.
    Else, compute, save and return.    
    """
    if os.path.exists(path):
        mean, std = load_stats(path)
    else:
        mean, std = normalise(dataset=dataset)
        save_stats(path=path, mean=mean, std=std)
    return (mean, std)

def open_tiff_image(img: Image):
    with rasterio.open(img.path, "r") as opened_img:
        img = opened_img.read()
    return img

def normalise(dataset):
    """Two-pass pixel-level computation of per-channel mean and std."""
    n = len(dataset)

    # Pass 1: per-channel mean (mean of per-image means == global mean for equal-size images)
    mean = np.zeros(13, dtype=np.float64)
    for img in tqdm(dataset, desc="Pass 1/2 — mean", unit="img"):
        img_read = open_tiff_image(img).astype(np.float64)  # (13, 64, 64)
        mean += img_read.mean(axis=(1, 2))
    mean /= n

    # Pass 2: per-channel variance — accumulate mean squared deviation per image
    var = np.zeros(13, dtype=np.float64)
    for img in tqdm(dataset, desc="Pass 2/2 — std ", unit="img"):
        img_read = open_tiff_image(img).astype(np.float64)
        var += ((img_read - mean[:, None, None]) ** 2).mean(axis=(1, 2))
    var /= n

    return mean.astype(np.float32), np.sqrt(var).astype(np.float32)

def save_stats(path, mean, std):
    np.savez(path, mean=mean, std=std)
    return "sucess"
    

def load_stats(path) -> Tuple:
    data = np.load(path)
    mean = data["mean"]
    std = data["std"]

    return (mean, std)