"""
Build a "model predictions on real, unseen imagery" showcase for the
portfolio website: several accurate predictions plus one honest hard case
(the known mixed-ice/water limitation), each showing the real patch, the
true AMSR2 label, and the model's prediction.

Uses the actual trained model (best.pth) on real held-out (val+test) data —
nothing staged. Needs torch, so run this yourself:

Run: python prediction_showcase.py
"""

import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import PATCHES_DIR, SeaIceDataset
from model import resnet
from model.resnet import CHECKPOINT_DIR
from raster_utils import patch_to_rgb
from split import split_data
from viz_theme import SUB_FS, THEMES, TITLE_FS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

DOCS_IMG_DIR = Path(__file__).parent / "docs" / "images"
DOCS_IMG_DIR.mkdir(parents=True, exist_ok=True)

EXAMPLES_PATH = Path(__file__).parent / "data" / "prediction_examples.json"

N_GOOD = 5


def collect_predictions(subset, dataset, model):
    results = []
    with torch.no_grad():
        for i in range(len(subset)):
            X, y = subset[i]
            pred = model(X.unsqueeze(0).to(model.device)).squeeze().item()
            true = y.item()
            underlying_idx = subset.indices[i]
            row = dataset.rows[underlying_idx]
            results.append(
                {
                    "filename": row["filename"],
                    "scene": row["source_scene"],
                    "true": true * 100,
                    "pred": pred * 100,
                    "error": abs(true - pred) * 100,
                }
            )
    return results


def pick_examples(results, n_good=N_GOOD):
    """Pick the single worst-error example as the honest hard case, plus
    n_good low-error examples spread across different scenes for variety.
    """
    hard = max(results, key=lambda r: r["error"])

    good = []
    seen_scenes = set()
    for r in sorted(results, key=lambda r: r["error"]):
        if r["filename"] == hard["filename"] or r["scene"] in seen_scenes:
            continue
        good.append(r)
        seen_scenes.add(r["scene"])
        if len(good) >= n_good:
            break

    return good, hard


def render_card(ax, r, theme, is_hard):
    patch = np.load(PATCHES_DIR / r["filename"])
    ax.imshow(patch_to_rgb(patch))
    ax.set_xticks([])
    ax.set_yticks([])

    border_color = theme["hard_color"] if is_hard else theme["good_color"]
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(border_color)
        spine.set_linewidth(3)

    caption = f"True: {r['true']:.0f}%   Pred: {r['pred']:.0f}%"
    ax.text(0.5, -0.09, caption, transform=ax.transAxes, ha="center", va="top",
             fontsize=SUB_FS + 0.5, color=theme["title_color"])

    if is_hard:
        header, header_color = "Known limitation", theme["hard_color"]
    else:
        header, header_color = f"off by {r['error']:.1f} pts", theme["caption_color"]
    ax.text(0.5, 1.06, header, transform=ax.transAxes, ha="center", va="bottom",
             fontsize=SUB_FS, fontweight="bold" if is_hard else "normal", color=header_color)


def build(theme_name, good, hard):
    theme = THEMES[theme_name]
    cards = good + [hard]
    n = len(cards)

    fig = plt.figure(figsize=(3.8 * n, 5.2), facecolor=theme["bg"])
    gs = fig.add_gridspec(1, n, wspace=0.15, left=0.02, right=0.98, top=0.72, bottom=0.12)

    fig.text(0.02, 0.94, "Model predictions on real, unseen imagery", fontsize=TITLE_FS,
              fontweight="bold", color=theme["title_color"])
    fig.text(0.02, 0.865,
              f"{len(good)} accurate predictions on held-out scenes, plus one honest hard "
              "case — the model still struggles with mixed ice/water",
              fontsize=SUB_FS, color=theme["caption_color"])

    for i, r in enumerate(cards):
        ax = fig.add_subplot(gs[0, i])
        render_card(ax, r, theme, is_hard=(r is hard))

    out = DOCS_IMG_DIR / f"prediction_showcase{theme['suffix']}.png"
    plt.savefig(out, dpi=150, facecolor=theme["bg"], bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved -> %s", out)


def main():
    dataset = SeaIceDataset()
    train, val, test = split_data(dataset=dataset)

    model = resnet.ResNet18MS()
    model.load(CHECKPOINT_DIR / "best.pth")
    model.eval()

    results = collect_predictions(val, dataset, model) + collect_predictions(test, dataset, model)
    logger.info("Collected %d held-out predictions", len(results))

    good, hard = pick_examples(results)
    logger.info("Hard case: %s (true=%.1f%%, pred=%.1f%%, error=%.1f)",
                hard["filename"], hard["true"], hard["pred"], hard["error"])

    for theme_name in THEMES:
        build(theme_name, good, hard)

    # Save the selection so other tools (e.g. the GIF montage) can reuse the
    # exact same curated examples without needing the model.
    EXAMPLES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(EXAMPLES_PATH, "w") as f:
        json.dump({"good": good, "hard": hard}, f, indent=2)
    logger.info("Saved example selection -> %s", EXAMPLES_PATH)


if __name__ == "__main__":
    main()
