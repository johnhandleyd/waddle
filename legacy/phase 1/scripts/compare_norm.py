"""
Compare two normalization stat methods:
  Method A (current): Welford over per-image means  -> std of means
  Method B (correct): std over all individual pixel values
"""
import sys
import numpy as np
import rasterio
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

ROOT = Path(r"C:\Users\johnh\Documents\Programming\Projects\waddle\phase 1\data\EuroSAT_MS")
N_IMAGES = 50  # small sample for speed

# ── collect image paths ───────────────────────────────────────────────────────
paths = []
for class_dir in sorted(ROOT.iterdir()):
    for tif in sorted(class_dir.glob("*.tif"))[:20]:   # 5 per class × 10 = 50
        paths.append(tif)
paths = paths[:N_IMAGES]
print(f"Using {len(paths)} images\n")

# ── Method A: variance of per-image means (current approach) ──────────────────
image_means = []
for p in paths:
    with rasterio.open(p) as src:
        arr = src.read().astype(np.float32)            # (13, 64, 64)
    image_means.append(arr.mean(axis=(1, 2)))          # (13,)
image_means = np.array(image_means)                    # (N, 13)

mean_A = image_means.mean(axis=0)                     # (13,)
std_A  = image_means.std(axis=0)                      # (13,)

# ── Method B: variance of all pixel values ────────────────────────────────────
all_pixels = []
for p in paths:
    with rasterio.open(p) as src:
        arr = src.read().astype(np.float32)            # (13, 64, 64)
    all_pixels.append(arr)
all_pixels = np.stack(all_pixels)                      # (N, 13, 64, 64)

mean_B = all_pixels.mean(axis=(0, 2, 3))              # (13,)
std_B  = all_pixels.std(axis=(0, 2, 3))               # (13,)

# ── Compare stds ──────────────────────────────────────────────────────────────
print(f"{'Band':>4}  {'Std A (means)':>15}  {'Std B (pixels)':>15}  {'Ratio B/A':>10}")
print("-" * 52)
for b in range(13):
    ratio = std_B[b] / std_A[b] if std_A[b] > 0 else float("inf")
    print(f"  {b:2d}  {std_A[b]:15.2f}  {std_B[b]:15.2f}  {ratio:10.1f}x")

# ── Effect on a real image after normalization ────────────────────────────────
with rasterio.open(paths[0]) as src:
    sample = src.read().astype(np.float32)             # (13, 64, 64)

norm_A = (sample - mean_A[:, None, None]) / std_A[:, None, None]
norm_B = (sample - mean_B[:, None, None]) / std_B[:, None, None]

print(f"\nSample image — band 3 (Red):")
print(f"  Raw pixel range : [{sample[3].min():.1f}, {sample[3].max():.1f}]")
print(f"  Method A norm   : mean={norm_A[3].mean():.3f}  std={norm_A[3].std():.3f}")
print(f"  Method B norm   : mean={norm_B[3].mean():.3f}  std={norm_B[3].std():.3f}")
print(f"\n  Method B std should be close to 1.0; Method A std will be ~{std_B[3]/std_A[3]:.0f}x too large.")
