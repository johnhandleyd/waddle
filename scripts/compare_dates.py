"""
Compare the same crop location across multiple S2 acquisition dates.

Useful for judging ambiguous coastline features (e.g. a floating ice tongue vs
sea ice/iceberg): land-connected ice stays essentially fixed in shape and
position year to year, while sea ice/icebergs vary or disappear between dates.

Also cross-checks AMSR2's own concentration/land-flag at that location for
each date, as an independent signal from a different sensor.

Run: python scripts/compare_dates.py [--lat LAT] [--lon LON] [--n N]
If --lat/--lon are omitted, auto-detects a land/ocean boundary point near the
top of the reference scene as a starting point for inspection.
"""

import argparse
import sys
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
import rasterio.warp
from rasterio.windows import Window

sys.path.insert(0, str(Path(__file__).parent.parent))
import scripts.preprocessing as pp
from utils.raster_utils import find_inside, normalise_rgb, vsizip


def find_default_target(zip_path: Path, margin: int = 200) -> tuple[float, float]:
    """Locate a land/ocean boundary pixel near the top (northernmost) of the
    scene — a reasonable default for inspecting an ambiguous feature.

    Candidates within `margin` pixels of any edge are excluded so the crop
    window used later doesn't run off the raster.
    """
    stack, h, w = pp.load_s2_bands(zip_path)
    land_mask = pp.build_land_mask(zip_path, h, w)
    crs, transform, _ = pp._s2_crs_transform(zip_path)

    rows, cols = np.where(land_mask[:-1, :] != land_mask[1:, :])
    in_bounds = (
        (rows >= margin)
        & (rows <= h - margin)
        & (cols >= margin)
        & (cols <= w - margin)
    )
    rows, cols = rows[in_bounds], cols[in_bounds]

    top_idx = np.argmin(rows)
    row, col = int(rows[top_idx]), int(cols[top_idx])

    x, y = transform * (col, row)
    (lon,), (lat,) = rasterio.warp.transform(crs, "EPSG:4326", [x], [y])
    return lat, lon


def read_crop_rgb(
    zip_path: Path, lat: float, lon: float, half_px: int = 150
) -> np.ndarray:
    """Windowed read of a small false-colour (NIR-Red-Green) crop centred on lat/lon.

    Fast — reads only the requested window, not the full scene.
    """
    with zipfile.ZipFile(zip_path) as zf:
        b08_inner = find_inside(zf, "_B08_10m.jp2")
        with rasterio.open(vsizip(zip_path, b08_inner)) as src:
            crs, transform = src.crs, src.transform
            (x,), (y,) = rasterio.warp.transform("EPSG:4326", crs, [lon], [lat])
            col, row = ~transform * (x, y)
            row, col = int(row), int(col)
            window = Window(col - half_px, row - half_px, half_px * 2, half_px * 2)
            b08 = src.read(1, window=window, boundless=True, fill_value=0).astype(
                np.float32
            )

        bands = {}
        for band, suffix in [("B04", "_B04_10m.jp2"), ("B03", "_B03_10m.jp2")]:
            inner = find_inside(zf, suffix)
            with rasterio.open(vsizip(zip_path, inner)) as src:
                bands[band] = src.read(
                    1, window=window, boundless=True, fill_value=0
                ).astype(np.float32)

    return np.stack(
        [normalise_rgb(b08), normalise_rgb(bands["B04"]), normalise_rgb(bands["B03"])],
        axis=-1,
    )


def check_amsr2(zip_path: Path, lat: float, lon: float) -> float | None:
    date = pp.parse_s2_date(zip_path)
    try:
        amsr2_path = pp.find_amsr2_file(date)
    except FileNotFoundError:
        return None
    ice, amsr2_lat, amsr2_lon = pp.load_amsr2_grid(amsr2_path)
    dist = np.sqrt((amsr2_lat - lat) ** 2 + (amsr2_lon - lon) ** 2)
    row, col = np.unravel_index(dist.argmin(), dist.shape)
    return float(ice[row, col])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lat", type=float, default=None)
    parser.add_argument("--lon", type=float, default=None)
    parser.add_argument("--n", type=int, default=6, help="number of dates to compare")
    args = parser.parse_args()

    zips = sorted(pp.S2_PATH.glob("*.zip"))
    if not zips:
        raise SystemExit("No S2 scenes found.")

    if args.lat is None or args.lon is None:
        print("No --lat/--lon given — auto-detecting an ambiguous coastline feature...")
        lat, lon = find_default_target(zips[0])
    else:
        lat, lon = args.lat, args.lon

    print(f"Target location: lat={lat:.5f}, lon={lon:.5f}")
    print(f"Paste into Google Maps / Google Earth as: {lat:.5f}, {lon:.5f}\n")

    n = min(args.n, len(zips))
    picks = [zips[i] for i in np.linspace(0, len(zips) - 1, n, dtype=int)]

    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4.5))
    if n == 1:
        axes = [axes]

    for ax, zip_path in zip(axes, picks):
        date = pp.parse_s2_date(zip_path)
        try:
            rgb = read_crop_rgb(zip_path, lat, lon)
            ax.imshow(rgb)
        except Exception as e:
            ax.text(
                0.5,
                0.5,
                f"read failed:\n{e}",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )

        amsr2_val = check_amsr2(zip_path, lat, lon)
        if amsr2_val is None:
            amsr2_label = "no AMSR2"
        elif amsr2_val > 100:
            amsr2_label = f"AMSR2: LAND flag ({amsr2_val:.0f})"
        else:
            amsr2_label = f"AMSR2: {amsr2_val:.0f}% ice"

        ax.set_title(f"{date}\n{amsr2_label}", fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    out_dir = Path(__file__).parent.parent / "data" / "verification"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "compare_dates.png"
    plt.savefig(out_path, dpi=120)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
