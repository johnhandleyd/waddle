"""
Draws the AMSR2 <-> Sentinel-2 footprint relationship: one 12.5km AMSR2
cell subdivided into a grid of ~24 much smaller 2.56km Sentinel-2 patches,
all of which inherit that single cell's concentration value as their label.

No data needed - this is a static explanatory diagram, not a data plot.

Run: python scripts/plot_patch_nesting.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).parent.parent))
from viz.viz_theme import SUB_FS, THEMES, TITLE_FS

ROOT = Path(__file__).parent.parent
DOCS_IMG_DIR = ROOT / "docs" / "images"
DOCS_IMG_DIR.mkdir(parents=True, exist_ok=True)

GRID_N = 5  # 5x5 patches approximates one 12.5km AMSR2 cell (2.56km each)
HIGHLIGHT_CELL = (2, 2)  # (col, row) of the example patch


def build(theme_name):
    theme = THEMES[theme_name]
    fig, ax = plt.subplots(figsize=(7, 6), facecolor=theme["bg"])
    ax.set_facecolor(theme["bg"])
    ax.set_xlim(-0.6, GRID_N + 0.6)
    ax.set_ylim(-0.9, GRID_N + 1.1)
    ax.set_aspect("equal")
    ax.axis("off")

    # AMSR2 cell boundary
    ax.add_patch(
        Rectangle(
            (0, 0),
            GRID_N,
            GRID_N,
            fill=False,
            edgecolor=theme["hard_color"],
            linewidth=2.5,
        )
    )

    # Sentinel-2 patch grid lines
    for i in range(1, GRID_N):
        ax.plot(
            [i, i], [0, GRID_N], color=theme["caption_color"], linewidth=0.8, alpha=0.5
        )
        ax.plot(
            [0, GRID_N], [i, i], color=theme["caption_color"], linewidth=0.8, alpha=0.5
        )

    # Highlighted example patch
    hc, hr = HIGHLIGHT_CELL
    ax.add_patch(
        Rectangle(
            (hc, hr),
            1,
            1,
            facecolor=theme["good_color"],
            alpha=0.55,
            edgecolor=theme["good_color"],
            linewidth=2,
        )
    )

    # "12.5 km" dimension across the top
    ax.annotate(
        "",
        xy=(GRID_N, GRID_N + 0.35),
        xytext=(0, GRID_N + 0.35),
        arrowprops=dict(arrowstyle="<->", color=theme["caption_color"]),
    )
    ax.text(
        GRID_N / 2,
        GRID_N + 0.55,
        "AMSR2 cell - 12.5 km",
        ha="center",
        fontsize=SUB_FS,
        color=theme["hard_color"],
        fontweight="bold",
    )

    # "2.56 km" dimension under the highlighted patch
    ax.annotate(
        "",
        xy=(hc + 1, hr - 0.25),
        xytext=(hc, hr - 0.25),
        arrowprops=dict(arrowstyle="<->", color=theme["good_color"]),
    )
    ax.text(
        hc + 0.5,
        hr - 0.55,
        "2.56 km",
        ha="center",
        fontsize=SUB_FS - 1,
        color=theme["good_color"],
        fontweight="bold",
    )

    # Caption box
    ax.text(
        0.5,
        -0.14,
        "~24 Sentinel-2 patches (256x256 px @ 10m) sit inside one AMSR2 cell\n"
        "and all inherit that cell's single concentration reading as their label.",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=SUB_FS,
        color=theme["caption_color"],
    )

    fig.text(
        0.5,
        0.97,
        "One label, many patches",
        fontsize=TITLE_FS,
        fontweight="bold",
        color=theme["title_color"],
        ha="center",
    )

    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    out = DOCS_IMG_DIR / f"patch_nesting{theme['suffix']}.png"
    plt.savefig(out, dpi=150, facecolor=theme["bg"])
    plt.close(fig)
    print(f"Saved -> {out}")


def main():
    for theme_name in THEMES:
        build(theme_name)


if __name__ == "__main__":
    main()
