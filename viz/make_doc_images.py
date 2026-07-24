"""
Generate example images referenced in README.md (sensor-artifact comparison).

Not part of the main pipeline — run manually if the README's example images
need refreshing after a pipeline change.

Run: python scripts/make_doc_images.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
import scripts.preprocessing as pp
from utils.raster_utils import patch_to_rgb

DOCS_IMG_DIR = Path(__file__).parent.parent / "docs" / "images"
DOCS_IMG_DIR.mkdir(parents=True, exist_ok=True)


def make_artifact_example():
    """Side-by-side: a real accepted patch vs. one flagged by artifact_score()."""
    import csv

    zip_path = next(pp.S2_PATH.glob("*20241211*.zip"))
    stack, h, w = pp.load_s2_bands(zip_path)

    worst_score, worst_patch = -1.0, None
    for r in range(0, h - pp.PATCH_SIZE + 1, pp.PATCH_SIZE):
        for c in range(0, w - pp.PATCH_SIZE + 1, pp.PATCH_SIZE):
            patch = stack[:, r : r + pp.PATCH_SIZE, c : c + pp.PATCH_SIZE]
            score = pp.artifact_score(patch)
            if score > worst_score:
                worst_score, worst_patch = score, patch

    # Pick a real, already-accepted patch from the manifest as the "normal" example
    with open(pp.MANIFEST_PATH, newline="") as f:
        manifest_rows = list(csv.DictReader(f))
    clean_row = manifest_rows[len(manifest_rows) // 2]
    clean_patch = np.load(pp.OUTPUT_DIR / clean_row["filename"])
    clean_score = float(clean_row["artifact_score"])

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    for ax, (title, patch, score) in zip(
        axes,
        [
            ("Normal patch (accepted)", clean_patch, clean_score),
            ("Flagged as artifact (rejected)", worst_patch, worst_score),
        ],
    ):
        ax.imshow(patch_to_rgb(patch))
        ax.set_title(f"{title}\nartifact_score = {score:.2f}", fontsize=10)
        ax.axis("off")
    plt.tight_layout()
    out = DOCS_IMG_DIR / "artifact_example.png"
    plt.savefig(out, dpi=120)
    print("Saved", out)


if __name__ == "__main__":
    make_artifact_example()
