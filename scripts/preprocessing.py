import csv
import datetime as dt
import logging
import zipfile
from pathlib import Path

import geopandas as gpd
import h5py
import numpy as np
import rasterio
import rasterio.features
import rasterio.warp
from rasterio.enums import Resampling
from shapely.geometry import box

from utils.raster_utils import find_inside, vsizip

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

S2_PATH = Path(__file__).parent / "data" / "sentinel2"
AMSR2_PATH = Path(__file__).parent / "data" / "amsr2"
COASTLINE_DIR = Path(__file__).parent / "data" / "coastline"

BANDS_10M = ["B02", "B03", "B04", "B08"]
BANDS_20M = ["B05", "B06", "B07", "B8A", "B11", "B12"]

# Scenes excluded entirely: sensor striping spread broadly enough across the
# scene that artifact_score can't cleanly separate corrupted patches from
# real ice texture (both produce similar roughness scores). See README.
BLOCKLISTED_SCENES = [
    "20241211T210529",  # widespread diagonal striping artifact
]


def parse_s2_date(path: Path) -> dt.date:
    """Extract the acquisition date from an S2 zip filename."""
    date_str = path.name.split("_")[2][:8]  # e.g. "20191011"
    return dt.datetime.strptime(date_str, "%Y%m%d").date()


def find_amsr2_file(date: dt.date) -> Path:
    """Return the AMSR2 .he5 file whose filename contains the given date."""
    year_dir = AMSR2_PATH / str(date.year)
    date_str = date.strftime("%Y%m%d")
    matches = list(year_dir.glob(f"*{date_str}*.he5"))
    if not matches:
        raise FileNotFoundError(f"No AMSR2 file for {date} in {year_dir}")
    return matches[0]


def _s2_crs_transform(zip_path: Path):
    """Return the CRS, affine transform, and bounds of the S2 10m grid."""
    with zipfile.ZipFile(zip_path) as zf:
        inner = find_inside(zf, f"_{BANDS_10M[0]}_10m.jp2")
        with rasterio.open(vsizip(zip_path, inner)) as src:
            return src.crs, src.transform, src.bounds


def build_land_mask(zip_path: Path, h: int, w: int) -> np.ndarray:
    """Build a boolean land+ice-shelf mask on the S2 10m grid.

    Reads the Natural Earth land polygons and Antarctic ice shelf polygons,
    reprojects them to the S2 scene CRS, and rasterizes onto the 10m grid.
    Returns True where a pixel is land or ice shelf (exclude), False for ocean (keep).
    """
    logger.info("Building land mask...")
    crs, transform, bounds = _s2_crs_transform(zip_path)

    # Convert scene bounds to lat/lon so we can clip before reprojecting.
    # Clipping first avoids NaN/Inf coordinates that appear when global polygons
    # are reprojected to a local UTM zone far from their geometry.
    left, bottom, right, top = rasterio.warp.transform_bounds(crs, "EPSG:4326", *bounds)
    scene_box_latlon = box(left, bottom, right, top)

    logger.info("Reading land shapefile...")
    land = gpd.read_file(f"zip://{COASTLINE_DIR / 'ne_10m_land.zip'}")
    logger.info("Reading ice shelf shapefile...")
    shelves = gpd.read_file(
        f"zip://{COASTLINE_DIR / 'ne_10m_antarctic_ice_shelves_polys.zip'}"
    )

    # Clip in lat/lon first, then reproject - keeps only local geometry
    land = land.clip(scene_box_latlon)
    shelves = shelves.clip(scene_box_latlon)

    logger.info("Reprojecting land (%d polygons)...", len(land))
    land = land.to_crs(crs)
    logger.info("Reprojecting ice shelves (%d polygons)...", len(shelves))
    shelves = shelves.to_crs(crs)

    geometries = [
        g
        for g in list(land.geometry) + list(shelves.geometry)
        if g is not None and not g.is_empty
    ]
    logger.info("Rasterizing %d geometries onto %d x %d grid...", len(geometries), h, w)
    mask = rasterio.features.rasterize(
        geometries,
        out_shape=(h, w),
        transform=transform,
        fill=0,
        default_value=1,
        dtype=np.uint8,
    )
    logger.info("Land mask: %.1f%% land/ice-shelf pixels", 100 * mask.mean())
    return mask.astype(bool)


def load_s2_bands(zip_path: Path) -> tuple[np.ndarray, int, int]:
    """Load 10 S2 bands from a zip into a (10, H, W) float32 array.

    10m bands (B02/03/04/08) are read at native resolution.
    20m bands (B05/06/07/B8A/B11/B12) are upsampled to the 10m grid via bilinear resampling.
    Returns the stack plus the grid dimensions (h, w) for use by subsequent loaders.
    """
    with zipfile.ZipFile(zip_path) as zf:
        ref_inner = find_inside(zf, f"_{BANDS_10M[0]}_10m.jp2")
        with rasterio.open(vsizip(zip_path, ref_inner)) as src:
            h, w = src.height, src.width
        logger.info("Reference grid: %d x %d px", h, w)

        bands = []
        for band in BANDS_10M:
            inner = find_inside(zf, f"_{band}_10m.jp2")
            with rasterio.open(vsizip(zip_path, inner)) as src:
                arr = src.read(1).astype(np.float32)
                bands.append(arr)
                logger.debug("Band %s shape: %s", band, arr.shape)
            logger.info("Loaded 10m band %s", band)

        for band in BANDS_20M:
            inner = find_inside(zf, f"_{band}_20m.jp2")
            with rasterio.open(vsizip(zip_path, inner)) as src:
                data = src.read(1, out_shape=(h, w), resampling=Resampling.bilinear)
                arr = data.astype(np.float32)
                bands.append(arr)
                logger.debug("Band %s shape: %s", band, arr.shape)
            logger.info("Loaded 20m band %s (upsampled to %d x %d)", band, h, w)

    logger.debug("Bands: \n%s", bands)

    stack = np.stack(bands, axis=0)
    logger.info("Band stack shape: %s  dtype: %s", stack.shape, stack.dtype)
    return stack, h, w


def load_scl(zip_path: Path, h: int, w: int) -> np.ndarray:
    """Load the Scene Classification Layer as a (H, W) uint8 array at the 10m grid.

    Nearest-neighbour resampling is used because SCL values are integer class labels.
    """
    logger.info("Loading SCL file...")
    with zipfile.ZipFile(zip_path) as zf:
        inner = find_inside(zf, "_SCL_20m.jp2")
        with rasterio.open(vsizip(zip_path, inner)) as src:
            data = src.read(1, out_shape=(h, w), resampling=Resampling.nearest)
            arr = data.astype(np.uint8)
            logger.debug("SCL shape: %s", arr.shape)
        return arr


AMSR2_DATASET = "HDFEOS/GRIDS/SpPolarGrid12km/Data Fields/SI_12km_SH_ICECON_DAY"
AMSR2_LAT = "HDFEOS/GRIDS/SpPolarGrid12km/lat"
AMSR2_LON = "HDFEOS/GRIDS/SpPolarGrid12km/lon"


def load_amsr2_grid(amsr2_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load the AMSR2 Southern Hemisphere ice concentration grid for one day.

    Returns (ice, lat, lon) arrays of shape (664, 632).
    Values >100 are fill values: 110 = missing, 120 = land - discard at patch level.
    """
    with h5py.File(amsr2_path, "r") as f:
        ice = f[AMSR2_DATASET][:]
        lat = f[AMSR2_LAT][:]
        lon = f[AMSR2_LON][:]
    logger.info(
        "Loaded AMSR2 grid: shape=%s, range=%d–%d", ice.shape, ice.min(), ice.max()
    )
    return ice, lat, lon


def get_patch_label(
    ice: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    patch_centre_lat: float,
    patch_centre_lon: float,
) -> float | None:
    """Return the AMSR2 concentration for the cell nearest to a patch centre.

    Returns None if the nearest cell holds a fill value (>100).
    """
    dist = np.sqrt((lat - patch_centre_lat) ** 2 + (lon - patch_centre_lon) ** 2)
    row, col = np.unravel_index(dist.argmin(), dist.shape)
    value = float(ice[row, col])
    if value > 100:
        return None
    return value


PATCH_SIZE = 256
CLOUD_MAX_FRACTION = 0.20  # discard patch if more than 20% cloud/shadow
OCEAN_MIN_FRACTION = 0.50  # discard patch if less than 50% usable ocean (water/ice)
INVALID_MAX_FRACTION = 0.05  # discard patch if more than 5% no-data/saturated pixels
ARTIFACT_SCORE_MAX = 1.0  # discard patch if any band's roughness score exceeds this

OUTPUT_DIR = Path(__file__).parent / "data" / "patches"
MANIFEST_PATH = Path(__file__).parent / "data" / "manifest.csv"


def artifact_score(stack_patch: np.ndarray) -> float:
    """Estimate how much a patch looks like sensor noise/striping rather than a
    natural surface.

    For each band, compares pixel-to-pixel roughness (mean absolute difference
    between neighbouring pixels) against that band's own spread (std). Natural
    surfaces — even textured ones like broken ice — score well under 1. Periodic
    noise or striping artifacts score much higher since adjacent pixels flip
    rapidly relative to the band's overall range. Returns the max score across
    bands, since an artifact often affects only one or two bands.
    """
    scores = []
    for band in stack_patch:
        std = band.std()
        if std < 1e-6:
            continue
        roughness = (
            np.abs(np.diff(band, axis=0)).mean() + np.abs(np.diff(band, axis=1)).mean()
        )
        scores.append(roughness / std)
    return max(scores) if scores else 0.0


def cut_patches(
    zip_path: Path,
    stack: np.ndarray,  # (10, H, W) band stack
    scl: np.ndarray,  # (H, W) scene classification
    land_mask: np.ndarray,  # (H, W) bool, True = land/ice-shelf
    ice: np.ndarray,
    amsr2_lat: np.ndarray,
    amsr2_lon: np.ndarray,  # AMSR2 grid
) -> list[dict]:
    """Slide a PATCH_SIZE window across the scene, filter, and save passing patches.

    Returns a list of manifest rows (dicts) for the patches that were saved.
    """
    crs, transform, _ = _s2_crs_transform(zip_path)
    _, h, w = stack.shape  # stack is (10, H, W)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    rejected = {"cloud": 0, "ocean": 0, "invalid": 0, "artifact": 0, "no_label": 0}

    # Walk the scene in PATCH_SIZExPATCH_SIZE steps
    for r in range(0, h - PATCH_SIZE + 1, PATCH_SIZE):
        for c in range(0, w - PATCH_SIZE + 1, PATCH_SIZE):
            # Slice the patch out of stack, scl, land_mask.
            stack_patch = stack[:, r : r + PATCH_SIZE, c : c + PATCH_SIZE]
            scl_patch = scl[r : r + PATCH_SIZE, c : c + PATCH_SIZE]
            land_mask_patch = land_mask[r : r + PATCH_SIZE, c : c + PATCH_SIZE]

            # Build boolean masks on the SCL patch.
            ocean = ~land_mask_patch  # True = ocean
            sea_ice = (scl_patch == 6) | (scl_patch == 11)  # Bands for water or ice
            cloud = (
                (scl_patch == 3)
                | (scl_patch == 8)
                | (scl_patch == 9)
                | (scl_patch == 10)
            )
            # No data (0) / saturated-defective (1) — genuinely missing or broken
            # pixels, not real surface content. Catches swath-edge padding.
            invalid = (scl_patch == 0) | (scl_patch == 1)

            cloud_frac = cloud.mean()  # % of pixels that are cloudy
            ocean_frac = (ocean & sea_ice).mean()  # % of pixels that are ocean
            invalid_frac = invalid.mean()  # % of pixels that are no-data/defective

            if cloud_frac > CLOUD_MAX_FRACTION:
                rejected["cloud"] += 1
                continue
            if ocean_frac < OCEAN_MIN_FRACTION:
                rejected["ocean"] += 1
                continue
            if invalid_frac > INVALID_MAX_FRACTION:
                rejected["invalid"] += 1
                continue

            # Sensor noise / striping artifacts: real surfaces don't produce this
            # much pixel-to-pixel roughness relative to a band's own spread.
            score = artifact_score(stack_patch)
            if score > ARTIFACT_SCORE_MAX:
                rejected["artifact"] += 1
                continue

            # Patch centre in lat/lon: pixel -> UTM (via transform) -> lat/lon (via warp).
            centre_row, centre_col = r + PATCH_SIZE // 2, c + PATCH_SIZE // 2
            x, y = transform * (centre_col, centre_row)  # pixel -> UTM metres
            (patch_lon,), (patch_lat,) = rasterio.warp.transform(  # UTM -> lat/lon
                crs, "EPSG:4326", [x], [y]
            )

            # Look up the AMSR2 label; skip if the nearest cell is a fill value.
            label = get_patch_label(ice, amsr2_lat, amsr2_lon, patch_lat, patch_lon)
            if label is None:
                rejected["no_label"] += 1
                continue

            # Save the patch and record a manifest row.
            fname = f"{zip_path.stem}_r{r}_c{c}.npy"
            np.save(OUTPUT_DIR / fname, stack_patch)
            rows.append(
                {
                    "filename": fname,
                    "label": label,
                    "source_scene": zip_path.name,
                    "row": r,
                    "col": c,
                    "cloud_frac": float(cloud_frac),
                    "ocean_frac": float(ocean_frac),
                    "invalid_frac": float(invalid_frac),
                    "artifact_score": float(score),
                }
            )

    logger.info(
        "Scene %s: %d patches saved | rejected — cloud=%d ocean=%d invalid=%d artifact=%d no_label=%d",
        zip_path.name,
        len(rows),
        rejected["cloud"],
        rejected["ocean"],
        rejected["invalid"],
        rejected["artifact"],
        rejected["no_label"],
    )
    return rows


def pipeline():
    all_rows = []
    for s2_zip_path in sorted(S2_PATH.glob("*.zip")):
        logger.info("=== Processing: %s ===", s2_zip_path.name)

        if any(blocked in s2_zip_path.name for blocked in BLOCKLISTED_SCENES):
            logger.warning("Skipping - scene is blocklisted (%s)", s2_zip_path.name)
            continue

        date = parse_s2_date(s2_zip_path)
        logger.info("Acquisition date: %s", date)

        try:
            amsr2_path = find_amsr2_file(date)
            logger.info("AMSR2 file: %s", amsr2_path.name)
        except FileNotFoundError as e:
            logger.warning("Skipping - %s", e)
            continue

        stack, h, w = load_s2_bands(s2_zip_path)
        scl = load_scl(s2_zip_path, h, w)
        land_mask = build_land_mask(s2_zip_path, h, w)
        ice, amsr2_lat, amsr2_lon = load_amsr2_grid(amsr2_path)

        scene_rows = cut_patches(
            s2_zip_path, stack, scl, land_mask, ice, amsr2_lat, amsr2_lon
        )
        all_rows.extend(scene_rows)

    write_manifest(all_rows)


def write_manifest(rows: list[dict]):
    """Append manifest rows to the CSV, writing the header only if the file is new."""
    if not rows:
        logger.warning("No patch rows to write.")
        return
    file_exists = MANIFEST_PATH.exists()
    with open(MANIFEST_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)
    logger.info("Wrote %d rows to %s", len(rows), MANIFEST_PATH)


if __name__ == "__main__":
    pipeline()
