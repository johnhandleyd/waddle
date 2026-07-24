"""
Step-by-step walkthrough of split_data with printed output.
"""
import sys, random
from pathlib import Path
from collections import defaultdict
from torch.utils.data import Subset

sys.path.insert(0, str(Path(__file__).parent.parent))

from dataset.eurosat import EuroSAT

ROOT = r"C:\Users\johnh\Documents\Programming\Projects\waddle\phase 1\data\EuroSAT_MS"
dataset = EuroSAT(ROOT)

TRAIN, VAL, TEST = 0.8, 0.1, 0.1
SEED = 43

# ── Step 1: enumerate(dataset.dataset) ───────────────────────────────────────
print("=== Step 1: enumerate(dataset.dataset) ===")
print("Gives us (index_in_dataset, Image) pairs.\n")
for idx, img in enumerate(dataset.dataset[:5]):
    print(f"  idx={idx}  class_int={img.class_int}  class_str={img.class_str}")
print("  ...\n")

# ── Step 2: build class_indices ───────────────────────────────────────────────
print("=== Step 2: class_indices after grouping ===")
print("Maps each class_int to a list of dataset indices belonging to that class.\n")
class_indices = defaultdict(list)
for idx, img in enumerate(dataset.dataset):
    class_indices[img.class_int].append(idx)

for class_int, indices in sorted(class_indices.items()):
    img = dataset.dataset[indices[0]]
    print(f"  class {class_int} ({img.class_str:25s}): {len(indices)} images, "
          f"first 5 indices: {indices[:5]}")
print()

# ── Step 3: shuffle + slice for one class ────────────────────────────────────
print("=== Step 3: shuffle + slice (showing class 0 only) ===")
ex_indices = class_indices[0].copy()
print(f"  Before shuffle (first 10): {ex_indices[:10]}")

rng = random.Random(SEED)
rng.shuffle(ex_indices)
print(f"  After  shuffle (first 10): {ex_indices[:10]}")

n = len(ex_indices)
train_end = int(n * TRAIN)
val_end   = int(n * (TRAIN + VAL))
print(f"\n  Total: {n}  |  train_end={train_end}  val_end={val_end}")
print(f"  Train indices (first 5): {ex_indices[:train_end][:5]}")
print(f"  Val   indices (first 5): {ex_indices[train_end:val_end][:5]}")
print(f"  Test  indices (first 5): {ex_indices[val_end:][:5]}\n")

# ── Step 4: full split + Subset sizes ────────────────────────────────────────
print("=== Step 4: final Subset sizes ===")
train_idx, val_idx, test_idx = [], [], []
rng = random.Random(SEED)
for indices in class_indices.values():
    indices = indices.copy()
    rng.shuffle(indices)
    n = len(indices)
    train_end = int(n * TRAIN)
    val_end   = int(n * (TRAIN + VAL))
    train_idx.extend(indices[:train_end])
    val_idx.extend(indices[train_end:val_end])
    test_idx.extend(indices[val_end:])

train = Subset(dataset, train_idx)
val   = Subset(dataset, val_idx)
test  = Subset(dataset, test_idx)

total = len(dataset)
print(f"  Total images : {total}")
print(f"  Train        : {len(train)}  ({100*len(train)/total:.1f}%)")
print(f"  Val          : {len(val)}  ({100*len(val)/total:.1f}%)")
print(f"  Test         : {len(test)}  ({100*len(test)/total:.1f}%)")
print(f"\n  Subset is not a copy — it holds indices into the original dataset.")
print(f"  train[0] calls dataset[train_idx[0]] under the hood.")
print(f"\n  train[0] shape: {train[0][0].shape}, label: {train[0][1]}")
