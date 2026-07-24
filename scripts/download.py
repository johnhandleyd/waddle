"""
Download Sentinel-2 L2A (CDSE) and AMSR2 sea ice concentration (NSIDC).

Set credentials in a .env file at the repo root — see .env.example.
"""

import calendar
import logging
import os
from pathlib import Path

import earthaccess
import requests
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv(Path(__file__).parent.parent / ".env")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
TILE_ID = "T58CEU"
YEARS = [2019, 2020, 2021, 2022, 2023, 2024, 2025]
# Oct-Dec: spring/early-summer melt onset. Jan-Mar: peak melt season through
# early freeze-up — adds low/mixed concentration examples. Apr-Sep cover polar
# night, but Apr and Sep may contain some partly light useful data. The rest is still excluded.
MONTHS = (1, 2, 3, 4, 9, 10, 11, 12)
CLOUD_MAX = 10  # percent
MCMURDO_BBOX = (163.0, -78.5, 167.0, -77.0)  # (W, S, E, N)

DATA_DIR = Path(__file__).parent.parent / "data"
S2_DIR = DATA_DIR / "sentinel2"
AMSR2_DIR = DATA_DIR / "amsr2"
COASTLINE_DIR = DATA_DIR / "coastline"

_NE_BASE = "https://naciscdn.org/naturalearth/10m/physical"
_NE_FILES = [
    "ne_10m_land.zip",  # land polygons (includes ice sheet)
    "ne_10m_antarctic_ice_shelves_polys.zip",  # Ross/Filchner/etc. ice shelves
]

# ── CDSE endpoints ────────────────────────────────────────────────────────────
_TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
_ODATA_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
_DOWNLOAD_URL = "https://download.dataspace.copernicus.eu/odata/v1/Products"


# ── CDSE auth ─────────────────────────────────────────────────────────────────
def _cdse_token() -> str:
    resp = requests.post(
        _TOKEN_URL,
        data={
            "grant_type": "password",
            "client_id": "cdse-public",
            "username": os.environ["CDSE_EMAIL"],
            "password": os.environ["CDSE_PASSWORD"],
        },
    )
    resp.raise_for_status()
    return resp.json()["access_token"]


# ── Shared date windows ───────────────────────────────────────────────────────
def _month_windows():
    """Yield (year, start_date, end_date) as plain ISO dates for each configured
    month across YEARS. Single source of truth for both S2 and AMSR2 queries,
    so they can't drift out of sync when MONTHS changes.
    """
    for year in YEARS:
        for month in MONTHS:
            last_day = calendar.monthrange(year, month)[1]
            yield year, f"{year}-{month:02d}-01", f"{year}-{month:02d}-{last_day}"


# ── Sentinel-2 ────────────────────────────────────────────────────────────────
def _s2_date_ranges():
    """Yield (start, end) ISO datetime strings for each configured month window."""
    for _year, start, end in _month_windows():
        yield f"{start}T00:00:00.000Z", f"{end}T23:59:59.999Z"


def query_sentinel2(token: str) -> list[dict]:
    """Return all matching S2 L2A products across configured years/months."""
    products = []
    for start, end in _s2_date_ranges():
        odata_filter = (
            f"Collection/Name eq 'SENTINEL-2'"
            f" and Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'productType'"
            f"   and att/OData.CSC.StringAttribute/Value eq 'S2MSI2A')"
            f" and contains(Name,'{TILE_ID}')"
            f" and ContentDate/Start gt {start}"
            f" and ContentDate/Start lt {end}"
            f" and Attributes/OData.CSC.DoubleAttribute/any(att:att/Name eq 'cloudCover'"
            f"   and att/OData.CSC.DoubleAttribute/Value le {CLOUD_MAX:.2f})"
        )
        url = _ODATA_URL
        while url:
            resp = requests.get(
                url, params={"$filter": odata_filter, "$top": 50}, timeout=30
            )
            resp.raise_for_status()
            data = resp.json()
            products.extend(data.get("value", []))
            url = data.get("@odata.nextLink")  # paginate
    logger.info("Found %d S2 products", len(products))
    return products


def download_sentinel2(products: list[dict]):
    S2_DIR.mkdir(parents=True, exist_ok=True)
    for product in products:
        name = product["Name"]
        dest = S2_DIR / f"{name}.zip"
        if dest.exists():
            logger.info("Skip (exists): %s", name)
            continue
        token = _cdse_token()  # fresh token per product — avoids 10-min expiry
        url = f"{_DOWNLOAD_URL}({product['Id']})/$value"
        logger.info("Downloading: %s", name)
        with requests.get(
            url, headers={"Authorization": f"Bearer {token}"}, stream=True, timeout=120
        ) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with (
                open(dest, "wb") as f,
                tqdm(total=total, unit="B", unit_scale=True, desc=name[:40]) as bar,
            ):
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
                    bar.update(len(chunk))


# ── Coastline ─────────────────────────────────────────────────────────────────
def download_coastline():
    """Download Natural Earth 10m land + ice shelf polygons (one-off, ~2 MB total)."""
    COASTLINE_DIR.mkdir(parents=True, exist_ok=True)
    for filename in _NE_FILES:
        dest = COASTLINE_DIR / filename
        if dest.exists():
            logger.info("Skip (exists): %s", filename)
            continue
        url = f"{_NE_BASE}/{filename}"
        logger.info("Downloading: %s", filename)
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with (
                open(dest, "wb") as f,
                tqdm(total=total, unit="B", unit_scale=True, desc=filename) as bar,
            ):
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
                    bar.update(len(chunk))


# ── AMSR2 ─────────────────────────────────────────────────────────────────────
def download_amsr2():
    """Download AU_SI12 (12.5 km daily sea ice concentration) for each configured
    month window — must stay aligned with the S2 query, via _month_windows().
    """
    earthaccess.login(
        strategy="environment"
    )  # reads EARTHDATA_USERNAME / EARTHDATA_PASSWORD
    AMSR2_DIR.mkdir(parents=True, exist_ok=True)

    for year, start, end in _month_windows():
        logger.info("Querying AMSR2 %s → %s", start, end)
        results = earthaccess.search_data(
            short_name="AU_SI12",
            temporal=(start, end),
            bounding_box=MCMURDO_BBOX,
        )
        logger.info("Found %d AMSR2 granules for %s → %s", len(results), start, end)
        if not results:
            logger.warning("No granules found for %s → %s, skipping.", start, end)
            continue
        earthaccess.download(results, local_path=str(AMSR2_DIR / str(year)))


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logger.info("=== Coastline ===")
    download_coastline()

    logger.info("=== Sentinel-2 ===")
    token = _cdse_token()
    products = query_sentinel2(token)
    download_sentinel2(products)

    logger.info("=== AMSR2 ===")
    download_amsr2()

    logger.info("Done.")
