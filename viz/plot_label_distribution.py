"""
Plot the distribution of AMSR2 concentration labels across the current
manifest — checks whether the melt-season (Jan-Mar) download actually
balanced the label distribution, or just made it bigger at the same skew.

No torch needed — pure manifest parsing + matplotlib.

Run: python scripts/plot_label_distribution.py
"""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from viz.viz_theme import SUB_FS, THEMES, TITLE_FS

ROOT = Path(__file__).parent.parent
MANIFEST_PATH = ROOT / "data" / "manifest.csv"
DOCS_IMG_DIR = ROOT / "docs" / "images"
DOCS_IMG_DIR.mkdir(parents=True, exist_ok=True)

BIN_EDGES = list(range(0, 101, 10))  # 0-10, 10-20, ..., 90-100


def build(theme_name, labels, n_scenes):
    theme = THEMES[theme_name]
    fig, ax = plt.subplots(figsize=(10, 5.5), facecolor=theme["bg"])
    ax.set_facecolor(theme["bg"])

    counts, edges, patches = ax.hist(
        labels,
        bins=BIN_EDGES,
        color=theme["good_color"],
        edgecolor=theme["bg"],
        linewidth=1.5,
    )
    for count, left in zip(counts, edges[:-1]):
        if count > 0:
            ax.text(
                left + 5,
                count + max(counts) * 0.015,
                f"{int(count)}",
                ha="center",
                fontsize=SUB_FS - 1,
                color=theme["caption_color"],
            )

    below_90 = sum(1 for l in labels if l < 90) / len(labels) * 100
    ax.text(
        0.02,
        0.95,
        f"{below_90:.0f}% of patches are below 90% concentration",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=SUB_FS,
        color=theme["caption_color"],
        bbox=dict(
            boxstyle="round,pad=0.4", facecolor=theme["legend_face"], edgecolor="none"
        ),
    )

    ax.set_xlabel(
        "Sea ice concentration (%)", fontsize=SUB_FS, color=theme["caption_color"]
    )
    ax.set_ylabel("Patch count", fontsize=SUB_FS, color=theme["caption_color"])
    ax.tick_params(colors=theme["caption_color"], labelsize=SUB_FS - 1)
    for spine in ax.spines.values():
        spine.set_color(theme["caption_color"])
        spine.set_alpha(0.3)

    fig.text(
        0.06,
        0.96,
        "Label distribution",
        fontsize=TITLE_FS,
        fontweight="bold",
        color=theme["title_color"],
    )
    fig.text(
        0.06,
        0.915,
        f"{len(labels)} patches across {n_scenes} scenes (Oct-Dec + Jan-Mar)",
        fontsize=SUB_FS,
        color=theme["caption_color"],
    )

    fig.tight_layout(rect=(0, 0, 1, 0.87))
    out = DOCS_IMG_DIR / f"label_distribution{theme['suffix']}.png"
    plt.savefig(out, dpi=150, facecolor=theme["bg"])
    plt.close(fig)
    print(f"Saved -> {out}")


def main():
    with open(MANIFEST_PATH, newline="") as f:
        rows = list(csv.DictReader(f))
    labels = [float(r["label"]) for r in rows]
    n_scenes = len(set(r["source_scene"] for r in rows))

    print(f"{len(labels)} patches, {n_scenes} scenes")
    print(f"Mean {np.mean(labels):.1f}%  Median {np.median(labels):.1f}%")

    for theme_name in THEMES:
        build(theme_name, labels, n_scenes)


if __name__ == "__main__":
    main()
