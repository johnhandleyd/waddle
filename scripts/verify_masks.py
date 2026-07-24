"""
Visually verify that build_land_mask / load_scl are correctly aligned with reality.

Reuses the actual pipeline functions from preprocessing.py (not a reimplementation),
so any bug in the real pipeline shows up here too.

Checks:
  1. Overlay the computed land_mask as a red contour on a true-colour image —
     the red line should trace the real coastline.
  2. Side-by-side: true-colour RGB, SCL classes, land_mask boolean.
  3. Numeric spot-check: McMurdo Station (known land, Ross Island) must fall
     inside the land_mask.

Run: python scripts/verify_masks.py [zip_filename]
"""

import argparse
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import rasterio.warp
from matplotlib.colors import ListedColormap

sys.path.insert(0, str(Path(__file__).parent.parent))
import scripts.preprocessing as pp
from utils.raster_utils import normalise_rgb

# Known land coordinate: McMurdo Station, Ross Island, Antarctica
MCMURDO_LAT = -77.8419
MCMURDO_LON = 166.6863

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


def latlon_to_pixel(lat: float, lon: float, crs, transform) -> tuple[int, int]:
    """Convert a lat/lon point to (row, col) pixel indices on the S2 10m grid."""
    (x,), (y,) = rasterio.warp.transform("EPSG:4326", crs, [lon], [lat])
    col, row = ~transform * (x, y)
    return int(row), int(col)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "filename", nargs="?", help="zip filename inside data/sentinel2/"
    )
    args = parser.parse_args()

    zip_path = (
        (pp.S2_PATH / args.filename)
        if args.filename
        else next(pp.S2_PATH.glob("*.zip"))
    )
    print(f"Verifying: {zip_path.name}\n")

    stack, h, w = pp.load_s2_bands(zip_path)
    scl = pp.load_scl(zip_path, h, w)
    land_mask = pp.build_land_mask(zip_path, h, w)
    crs, transform, _ = pp._s2_crs_transform(zip_path)

    # --- Numeric spot-check: McMurdo Station should be land ---
    row, col = latlon_to_pixel(MCMURDO_LAT, MCMURDO_LON, crs, transform)
    in_bounds = 0 <= row < h and 0 <= col < w
    if in_bounds:
        is_land = bool(land_mask[row, col])
        scl_val = int(scl[row, col])
        print(f"McMurdo Station -> pixel ({row}, {col})")
        print(f"  land_mask says: {'LAND' if is_land else 'OCEAN'} (expected LAND)")
        print(
            f"  SCL class at that pixel: {scl_val} ({SCL_CLASSES.get(scl_val, ('unknown',))[0]})"
        )
        print(
            f"  {'PASS' if is_land else 'FAIL — McMurdo Station not flagged as land!'}\n"
        )
    else:
        print(
            "McMurdo Station falls outside this scene's extent — skipping spot-check.\n"
        )

    # --- Visual comparison ---
    # B08/B04/B03 false colour (NIR-Red-Green) — bands 3, 2, 1 in our BANDS_10M order
    b08, b04, b03 = stack[3], stack[2], stack[1]
    s = 8  # downsample factor for display
    rgb = np.stack(
        [
            normalise_rgb(b08[::s, ::s]),
            normalise_rgb(b04[::s, ::s]),
            normalise_rgb(b03[::s, ::s]),
        ],
        axis=-1,
    )
    scl_ds = scl[::s, ::s]
    land_mask_ds = land_mask[::s, ::s]

    fig, axes = plt.subplots(1, 4, figsize=(26, 7))
    fig.suptitle(f"Mask verification: {zip_path.name}", fontsize=10)

    axes[0].imshow(rgb)
    axes[0].contour(land_mask_ds, levels=[0.5], colors="red", linewidths=1.5)
    axes[0].set_title("False colour + land_mask contour (red)")

    cmap = ListedColormap([SCL_CLASSES.get(i, ("", "#000000"))[1] for i in range(12)])
    axes[1].imshow(scl_ds, cmap=cmap, vmin=0, vmax=11, interpolation="nearest")
    patches = [
        mpatches.Patch(color=c, label=f"{v}: {n}")
        for v, (n, c) in SCL_CLASSES.items()
        if (scl_ds == v).any()
    ]
    axes[1].legend(handles=patches, fontsize=6, loc="lower left")
    axes[1].set_title("SCL classes")

    axes[2].imshow(land_mask_ds, cmap="gray")
    axes[2].set_title("land_mask (white = land/ice-shelf, black = ocean)")

    # Zoomed crop centred on a coastline transition, for pixel-level inspection
    boundary_rows, boundary_cols = np.where(land_mask_ds[:-1, :] != land_mask_ds[1:, :])
    if len(boundary_rows) > 0:
        mid = len(boundary_rows) // 2
        cr, cc = boundary_rows[mid], boundary_cols[mid]
        half = 40
        r0, r1 = max(0, cr - half), min(land_mask_ds.shape[0], cr + half)
        c0, c1 = max(0, cc - half), min(land_mask_ds.shape[1], cc + half)
        axes[3].imshow(rgb[r0:r1, c0:c1])
        axes[3].contour(
            land_mask_ds[r0:r1, c0:c1], levels=[0.5], colors="red", linewidths=2
        )
        axes[3].set_title("Zoomed coastline crop")
    else:
        axes[3].set_title("No land/ocean boundary found")

    for ax in axes:
        ax.axis("off")
    plt.tight_layout()

    out_dir = Path(__file__).parent.parent / "data" / "verification"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"verify_masks_{zip_path.stem[:20]}.png"
    plt.savefig(out_path, dpi=120)
    print(f"Saved comparison figure -> {out_path}")


if __name__ == "__main__":
    main()
