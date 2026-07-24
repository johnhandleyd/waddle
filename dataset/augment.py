import random

import torch
from torch.utils.data import Dataset


class AugmentedSubset(Dataset):
    """Wraps a Subset and applies a random flip/rotation to each patch.

    Sea ice concentration is a scalar describing the whole patch, invariant
    under any spatial transform — only the patch tensor changes, the label
    doesn't. Safe for satellite imagery specifically because there's no
    canonical "up" direction, unlike natural photos.

    Only wrap the training subset — val/test must see real, unmodified data.
    """

    def __init__(self, subset):
        self.subset = subset

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        X, y = self.subset[idx]

        if random.random() < 0.5:
            X = torch.flip(X, dims=[2])  # left-right
        if random.random() < 0.5:
            X = torch.flip(X, dims=[1])  # up-down

        k = random.randint(0, 3)
        if k > 0:
            X = torch.rot90(X, k, dims=[1, 2])

        return X, y
