import random
from collections import defaultdict
from torch.utils.data import Subset
from typing import Tuple


def split_data(dataset, seed: int = 43) -> Tuple[Subset, Subset, Subset]:
    TRAIN, VAL, TEST = 0.8, 0.1, 0.1

    # Group dataset indices by class
    class_indices = defaultdict(list)
    for idx, img in enumerate(dataset.dataset):
        class_indices[img.class_int].append(idx)

    train_idx, val_idx, test_idx = [], [], []

    rng = random.Random(seed)
    for indices in class_indices.values():
        indices = indices.copy()
        rng.shuffle(indices)

        n = len(indices)
        train_end = int(n * TRAIN)
        val_end   = int(n * (TRAIN + VAL))

        train_idx.extend(indices[:train_end])
        val_idx.extend(indices[train_end:val_end])
        test_idx.extend(indices[val_end:])

    return (
        Subset(dataset, train_idx),
        Subset(dataset, val_idx),
        Subset(dataset, test_idx),
    )
