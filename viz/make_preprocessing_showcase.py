"""
Build a polished 4-panel "preprocessing pipeline in action" graphic for the
portfolio website: raw imagery -> SCL classification -> land/ocean mask ->
labeled training patches. Generates both a light-theme and dark-theme version.

Uses real pipeline functions and real data throughout — nothing staged.

Run: python scripts/make_preprocessing_showcase.py
"""

import csv
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

sys.path.insert(0, str(Path(__file__).parent.parent))
import scripts.preprocessing as pp
from utils.raster_utils import patch_to_rgb
from viz.viz_theme import THEMES, step_badge, title_and_caption

DOCS_IMG_DIR = Path(__file__).parent.parent / "docs" / "images"
DOCS_IMG_DIR.mkdir(parents=True, exist_ok=True)

REFERENCE_SCENE = "20191011T200529"  # same scene used throughout the README
CROP = (1700, 4900, 1700, 4900)  # r0, r1, c0, c1 — chosen for a rich, visible coastline

SCL_CLASSES = {
    0: ("No data", "#1a1a1a"),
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
    11: ("Snow / Ice", "#ff96ff"),
}


def build(theme_name, rgb_crop, scl_crop, mask_crop, picks):
    theme = THEMES[theme_name]

    fig = plt.figure(figsize=(22, 6.2), facecolor=theme["bg"])
    gs = fig.add_gridspec(
        1, 4, wspace=0.12, left=0.02, right=0.98, top=0.78, bottom=0.05
    )

    # --- Panel 1: raw imagery ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(rgb_crop)
    step_badge(ax1, 1, theme)
    title_and_caption(
        ax1,
        "Raw Sentinel-2 imagery",
        "False-colour composite (NIR–Red–Green)\nice/snow appears bright, open water dark",
        theme,
    )
    ax1.axis("off")

    # --- Panel 2: SCL classification ---
    ax2 = fig.add_subplot(gs[0, 1])
    cmap = ListedColormap([SCL_CLASSES.get(i, ("", "#000000"))[1] for i in range(12)])
    ax2.imshow(scl_crop, cmap=cmap, vmin=0, vmax=11, interpolation="nearest")
    step_badge(ax2, 2, theme)
    title_and_caption(
        ax2,
        "Classify every pixel",
        "Sentinel-2's Scene Classification Layer:\nwater, ice, cloud, land — per pixel",
        theme,
    )
    present = sorted(set(np.unique(scl_crop).tolist()))
    handles = [
        mpatches.Patch(color=SCL_CLASSES[v][1], label=SCL_CLASSES[v][0])
        for v in present
        if v in SCL_CLASSES
    ]
    legend = ax2.legend(handles=handles, fontsize=8, loc="lower right", framealpha=0.9)
    legend.get_frame().set_facecolor(theme["legend_face"])
    legend.get_frame().set_edgecolor(theme["legend_face"])
    for text in legend.get_texts():
        text.set_color(theme["legend_text"])
    ax2.axis("off")

    # --- Panel 3: land/ocean mask ---
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.imshow(rgb_crop)
    ax3.contour(mask_crop, levels=[0.5], colors="#ff3b30", linewidths=2)
    step_badge(ax3, 3, theme)
    title_and_caption(
        ax3,
        "Separate sea ice from land ice",
        "SCL alone can't tell them apart — a coastline\nmask (red) fills the gap",
        theme,
    )
    ax3.axis("off")

    # --- Panel 4: labeled training patches (2x2 mosaic) ---
    ax4 = fig.add_subplot(gs[0, 3])
    step_badge(ax4, 4, theme)
    title_and_caption(
        ax4,
        "Labeled training patches",
        "256×256 px windows, each paired with a real\nAMSR2 ice-concentration label",
        theme,
    )
    ax4.axis("off")

    gap = 0.04
    cell = (1 - gap) / 2
    for i, row in enumerate(picks):
        r, c = i // 2, i % 2
        x0 = c * (cell + gap)
        y0 = 1 - cell - r * (cell + gap)
        inset = ax4.inset_axes([x0, y0, cell, cell])
        patch = np.load(pp.OUTPUT_DIR / row["filename"])
        inset.imshow(patch_to_rgb(patch))
        inset.text(
            0.05,
            0.08,
            f"{float(row['label']):.0f}% ice",
            transform=inset.transAxes,
            fontsize=9,
            color="white",
            fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor="black",
                alpha=0.55,
                edgecolor="none",
            ),
        )
        inset.set_xticks([])
        inset.set_yticks([])

    out = DOCS_IMG_DIR / f"preprocessing_showcase{theme['suffix']}.png"
    plt.savefig(out, dpi=150, facecolor=theme["bg"], bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out}")


def main():
    zip_path = next(pp.S2_PATH.glob(f"*{REFERENCE_SCENE}*.zip"))
    print(f"Using scene: {zip_path.name}")

    stack, h, w = pp.load_s2_bands(zip_path)
    scl = pp.load_scl(zip_path, h, w)
    land_mask = pp.build_land_mask(zip_path, h, w)

    r0, r1, c0, c1 = CROP
    rgb_crop = patch_to_rgb(stack[:, r0:r1, c0:c1])
    scl_crop = scl[r0:r1, c0:c1]
    mask_crop = land_mask[r0:r1, c0:c1]

    with open(pp.MANIFEST_PATH, newline="") as f:
        rows = [r for r in csv.DictReader(f) if REFERENCE_SCENE in r["source_scene"]]
    picks = [rows[i] for i in np.linspace(0, len(rows) - 1, 4, dtype=int)]

    for theme_name in THEMES:
        build(theme_name, rgb_crop, scl_crop, mask_crop, picks)


if __name__ == "__main__":
    main()
