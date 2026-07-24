"""
Explore the band and SCL structure of one Sentinel-2 L2A .SAFE zip.

Prints:
  - All band files grouped by resolution
  - SCL class distribution (pixel counts + percentages)
  - Figure: SCL map + false-colour composite (B08/B04/B03)

Run: python scripts/explore_safe.py
"""

import argparse
import sys
import zipfile
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.raster_utils import find_inside, normalise_rgb, vsizip

_S2_DIR = Path(__file__).parent.parent / "data" / "sentinel2"
_parser = argparse.ArgumentParser()
_parser.add_argument(
    "filename",
    nargs="?",
    help="zip filename inside data/sentinel2/ (default: first zip found)",
)
_args = _parser.parse_args()

if _args.filename:
    SAFE_ZIP = _S2_DIR / _args.filename
else:
    SAFE_ZIP = next(_S2_DIR.glob("*.zip"))

SCL_CLASSES = {
    0: ("No data", "#000000"),
    1: ("Saturated", "#ff0000"),
    2: ("Dark area", "#2d2d2d"),
    3: ("Cloud shadow", "#643200"),
    4: ("Vegetation", "#00a000"),
    5: ("Bare soil", "#ffe65a"),
    6: ("Water", "#0064ff"),
    7: ("Unclassified", "#808080"),
    8: ("Cloud (med)", "#c0c0c0"),
    9: ("Cloud (high)", "#ffffff"),
    10: ("Thin cirrus", "#64c8ff"),
    11: ("Snow/Ice", "#ff96ff"),
}


def list_bands(zf: zipfile.ZipFile) -> dict[str, list[str]]:
    """Group JP2 band files by resolution folder."""
    by_res: dict[str, list[str]] = {"R10m": [], "R20m": [], "R60m": []}
    for name in sorted(zf.namelist()):
        for res in by_res:
            if f"IMG_DATA/{res}" in name and name.endswith(".jp2"):
                by_res[res].append(Path(name).name)
    return by_res


def scl_distribution(scl: np.ndarray) -> None:
    total = scl.size
    print(f"\n{'SCL class distribution':=<45}")
    print(f"  {'Value':<6} {'Class':<20} {'Pixels':>9}  {'%':>6}")
    print(f"  {'-' * 5} {'-' * 19} {'-' * 9}  {'-' * 6}")
    for val, (name, _) in SCL_CLASSES.items():
        count = int((scl == val).sum())
        if count > 0:
            print(f"  {val:<6} {name:<20} {count:>9,}  {100 * count / total:>5.1f}%")

    sea_ice = int(((scl == 6) | (scl == 11)).sum())
    land = int(((scl == 4) | (scl == 5)).sum())
    cloud = int(((scl == 3) | (scl == 8) | (scl == 9) | (scl == 10)).sum())
    print(f"\n  Usable sea/ice pixels : {100 * sea_ice / total:.1f}%")
    print(f"  Land pixels           : {100 * land / total:.1f}%")
    print(f"  Cloud/shadow pixels   : {100 * cloud / total:.1f}%")


def plot(scl: np.ndarray, rgb: np.ndarray, zip_name: str) -> None:
    colours = [SCL_CLASSES.get(i, ("", "#000000"))[1] for i in range(12)]
    cmap = ListedColormap(colours)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(zip_name, fontsize=9)

    axes[0].imshow(scl, cmap=cmap, vmin=0, vmax=11, interpolation="nearest")
    axes[0].set_title("SCL - Scene Classification")
    patches = [
        mpatches.Patch(color=c, label=f"{v}: {n}")
        for v, (n, c) in SCL_CLASSES.items()
        if (scl == v).any()
    ]
    axes[0].legend(handles=patches, fontsize=7, loc="lower left")

    axes[1].imshow(rgb)
    axes[1].set_title("False colour: B08 / B04 / B03 (NIR-Red-Green)")

    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def load_band(
    zf: zipfile.ZipFile, zip_path: Path, suffix: str, out_shape: tuple | None = None
) -> np.ndarray:
    inner = find_inside(zf, suffix)
    with rasterio.open(vsizip(zip_path, inner)) as src:
        data = src.read(1).astype(np.float32)
        if out_shape and data.shape != out_shape:
            # Simple nearest-neighbour upsample via rasterio reproject
            from rasterio import transform
            from rasterio.enums import Resampling
            from rasterio.warp import reproject

            out = np.empty(out_shape, dtype=np.float32)
            reproject(
                data,
                out,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=transform.from_bounds(
                    *src.bounds, out_shape[1], out_shape[0]
                ),
                dst_crs=src.crs,
                resampling=Resampling.nearest,
            )
            return out
    return data


if __name__ == "__main__":
    print(f"Exploring: {SAFE_ZIP.name}\n")

    with zipfile.ZipFile(SAFE_ZIP) as zf:
        # ── Band listing ─────────────────────────────────────────────────────
        # bands = list_bands(zf)
        # for res, files in bands.items():
        #     print(f"{res}:")
        #     for f in files:
        #         print(f"  {f}")
        #     print()

        # ── SCL ──────────────────────────────────────────────────────────────
        scl_inner = find_inside(zf, "_SCL_20m.jp2")
        with rasterio.open(vsizip(SAFE_ZIP, scl_inner)) as src:
            scl = src.read(1)
            scl_shape = scl.shape
        scl_distribution(scl)

        # ── False-colour composite (B08/B04/B03 at 10m, downsampled for display)
        b08 = load_band(zf, SAFE_ZIP, "_B08_10m.jp2")
        b04 = load_band(zf, SAFE_ZIP, "_B04_10m.jp2")
        b03 = load_band(zf, SAFE_ZIP, "_B03_10m.jp2")

        # Downsample 4× for display speed
        s = 4
        rgb = np.stack(
            [
                normalise_rgb(b08[::s, ::s]),
                normalise_rgb(b04[::s, ::s]),
                normalise_rgb(b03[::s, ::s]),
            ],
            axis=-1,
        )
        scl_ds = scl[:: s * 2, :: s * 2]  # SCL is 20m so half the pixels

        # ── Upsampling comparison ─────────────────────────────────────────────
        b11_native = load_band(zf, SAFE_ZIP, "_B11_20m.jp2")
        b11_up = load_band(
            zf, SAFE_ZIP, "_B11_20m.jp2", out_shape=(b08.shape[0], b08.shape[1])
        )

        crop_r, crop_c, size = 200, 200, 10  # 10 px @ 20m - individual pixels visible
        native_crop = b11_native[crop_r : crop_r + size, crop_c : crop_c + size]
        up_crop = b11_up[
            crop_r * 2 : (crop_r + size) * 2, crop_c * 2 : (crop_c + size) * 2
        ]

    plot(scl_ds, rgb, SAFE_ZIP.name)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle(
        "Bilinear upsampling: B11 native 20m vs upsampled to 10m\n"
        "(same geographic area - twice the pixels)"
    )
    for ax, img, title in zip(
        axes,
        [native_crop, up_crop],
        [
            f"Native 20m  ({size}×{size} px)",
            f"Upsampled 10m  ({size * 2}×{size * 2} px)",
        ],
    ):
        ax.imshow(normalise_rgb(img), cmap="gray", interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.show()
