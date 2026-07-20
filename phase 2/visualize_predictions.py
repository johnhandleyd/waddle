"""
Visualize model predictions on the test set:
  1. Scatter plot of true vs. predicted concentration, coloured by scene —
     shows which scenes the model handles well vs. poorly, and whether error
     is a general miscalibration or concentrated in specific scenes.
  2. Grid of the worst-error patches for a chosen scene, with their false-
     colour imagery and true/predicted values, so you can see what those
     patches actually look like.

Run: python visualize_predictions.py [--scene SUBSTRING] [--top-k N]
"""

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import PATCHES_DIR, SeaIceDataset
from model import resnet
from model.resnet import CHECKPOINT_DIR
from split import split_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def normalise_rgb(arr: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(arr, 2), np.percentile(arr, 98)
    return np.clip((arr - lo) / (hi - lo + 1e-6), 0, 1)


def patch_to_rgb(patch: np.ndarray) -> np.ndarray:
    """(10, 256, 256) raw band stack -> false-colour RGB (NIR-Red-Green)."""
    b08, b04, b03 = patch[3], patch[2], patch[1]
    return np.stack(
        [normalise_rgb(b08), normalise_rgb(b04), normalise_rgb(b03)], axis=-1
    )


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


def plot_scatter(results, out_path):
    scenes = sorted(set(r["scene"] for r in results))
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(7, 7))
    for i, scene in enumerate(scenes):
        pts = [r for r in results if r["scene"] == scene]
        true_vals = [p["true"] for p in pts]
        pred_vals = [p["pred"] for p in pts]
        short = scene[:30] + "..."
        ax.scatter(true_vals, pred_vals, s=12, alpha=0.6, color=cmap(i % 10), label=short)
    ax.plot([0, 100], [0, 100], "k--", linewidth=1, label="perfect prediction")
    ax.set_xlabel("True concentration (%)")
    ax.set_ylabel("Predicted concentration (%)")
    ax.set_title("Test set: true vs predicted concentration, by scene")
    ax.legend(fontsize=7, loc="upper left")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    logger.info("Saved scatter -> %s", out_path)


def plot_worst_patches(results, scene_substring, top_k, out_path):
    scene_results = [r for r in results if scene_substring in r["scene"]]
    if not scene_results:
        logger.warning("No results found for scene containing %r", scene_substring)
        return
    scene_results.sort(key=lambda r: -r["error"])
    top = scene_results[:top_k]

    n = len(top)
    cols = min(n, 5)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = np.array(axes).reshape(-1)

    for ax, r in zip(axes, top):
        patch = np.load(PATCHES_DIR / r["filename"])
        rgb = patch_to_rgb(patch)
        ax.imshow(rgb)
        ax.set_title(
            f"true={r['true']:.0f}%  pred={r['pred']:.0f}%\nerror={r['error']:.0f} pts",
            fontsize=9,
        )
        ax.axis("off")

    for ax in axes[len(top):]:
        ax.axis("off")

    fig.suptitle(f"Worst {n} patches — {scene_substring}", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    logger.info("Saved worst-patch grid -> %s", out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scene",
        default="20241211T210529",
        help="substring to match the target scene filename (default: the worst-performing test scene)",
    )
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    dataset = SeaIceDataset()
    train, val, test = split_data(dataset=dataset)

    model = resnet.ResNet18MS()
    model.load(CHECKPOINT_DIR / "best.pth")
    model.eval()

    results = collect_predictions(test, dataset, model)

    out_dir = Path(__file__).parent / "data" / "verification"
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_scatter(results, out_dir / "test_scatter.png")
    plot_worst_patches(results, args.scene, args.top_k, out_dir / "worst_patches.png")
