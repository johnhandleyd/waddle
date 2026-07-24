"""
Per-scene MAE breakdown on val and test sets, using the best checkpoint.

Diagnoses whether test-set error is driven by one or two unusually hard
scenes (split noise) or spread evenly across all test scenes (a real
generalisation gap). Also prints each scene's mean true vs. predicted
concentration, to check whether error correlates with concentration level
(e.g. lower-concentration scenes being harder due to under-representation
in training data).
"""

import logging
from collections import defaultdict

import torch

from dataset.dataset import SeaIceDataset
from dataset.split import split_data
from model import resnet
from model.resnet import CHECKPOINT_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def per_scene_breakdown(subset, dataset, model):
    scene_true = defaultdict(list)
    scene_pred = defaultdict(list)
    all_true = []
    all_pred = []

    with torch.no_grad():
        for i in range(len(subset)):
            X, y = subset[i]
            X = X.unsqueeze(0).to(model.device)
            pred = model(X).squeeze().item()
            true = y.item()

            underlying_idx = subset.indices[i]
            scene = dataset.rows[underlying_idx]["source_scene"]
            scene_true[scene].append(true * 100)
            scene_pred[scene].append(pred * 100)
            all_true.append(true * 100)
            all_pred.append(pred * 100)

    rows = []
    for scene in scene_true:
        true_vals = scene_true[scene]
        pred_vals = scene_pred[scene]
        n = len(true_vals)
        mean_true = sum(true_vals) / n
        mean_pred = sum(pred_vals) / n
        mae = sum(abs(t - p) for t, p in zip(true_vals, pred_vals)) / n
        rows.append((scene, n, mean_true, mean_pred, mae))

    rows.sort(key=lambda r: -r[4])  # worst MAE first
    return rows, all_true, all_pred


def overall_metrics(all_true, all_pred):
    n = len(all_true)
    mean_true = sum(all_true) / n
    mae = sum(abs(t - p) for t, p in zip(all_true, all_pred)) / n
    rmse = (sum((t - p) ** 2 for t, p in zip(all_true, all_pred)) / n) ** 0.5
    ss_res = sum((t - p) ** 2 for t, p in zip(all_true, all_pred))
    ss_tot = sum((t - mean_true) ** 2 for t in all_true)
    r2 = 1 - ss_res / ss_tot
    return mae, rmse, r2


def print_table(title, rows, all_true, all_pred):
    print(f"\n{title}")
    print(f"{'Scene':<55} {'N':>5} {'True%':>8} {'Pred%':>8} {'MAE':>8}")
    print("-" * 90)
    for scene, n, mean_true, mean_pred, mae in rows:
        short = scene[:52] + "..." if len(scene) > 55 else scene
        print(f"{short:<55} {n:>5} {mean_true:>7.1f}% {mean_pred:>7.1f}% {mae:>7.2f}%")
    mae, rmse, r2 = overall_metrics(all_true, all_pred)
    print(f"\nOverall MAE:  {mae:.2f}%")
    print(f"Overall RMSE: {rmse:.2f}%")
    print(f"Overall R2:   {r2:.4f}")


if __name__ == "__main__":
    dataset = SeaIceDataset()
    train, val, test = split_data(dataset=dataset)

    model = resnet.ResNet18MS()
    model.load(CHECKPOINT_DIR / "best.pth")
    model.eval()

    val_rows, val_true, val_pred = per_scene_breakdown(val, dataset, model)
    print_table("=== Validation set, per scene ===", val_rows, val_true, val_pred)

    test_rows, test_true, test_pred = per_scene_breakdown(test, dataset, model)
    print_table("=== Test set, per scene ===", test_rows, test_true, test_pred)
