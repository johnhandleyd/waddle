import os
import zipfile
from pathlib import Path

S2_DATA = (
    Path(__file__).parent.parent
    / "data"
    / "sentinel2"
    / "S2B_MSIL2A_20191011T200529_N0500_R099_T58CEU_20230527T213359.SAFE.zip"
)

OUTPUT = Path(__file__).parent / "data" / "sentinel2"

if not os.path.exists(OUTPUT):
    os.makedirs(OUTPUT)


def unzip_file(file_path: Path, output_path: Path):
    with zipfile.ZipFile(file_path, "r") as data:
        data.extractall(output_path)


def inspect_file(path: Path):
    pass


unzip_file(file_path=S2_DATA, output_path=OUTPUT)
