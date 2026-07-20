import logging
import random
from collections import defaultdict
from typing import Tuple

from dataset import SeaIceDataset
from torch.utils.data import Subset

logger = logging.getLogger(__name__)

TRAIN, VAL, TEST = 0.8, 0.1, 0.1
N_STRATA = 4  # quartile bins of scene-level mean concentration


def split_data(dataset: SeaIceDataset, seed: int = 43) -> Tuple[Subset, Subset, Subset]:
    """Stratified 80/10/10 split by source scene, not by patch.

    Patches cut from the same S2 scene are spatially and temporally correlated -
    splitting by patch would let train and test see near-identical ice conditions,
    inflating test performance. Instead every patch from a given scene goes
    entirely into one split. Scenes are stratified by their mean concentration so
    train/val/test each see a similar spread of ice conditions.
    """
    scene_indices = defaultdict(list)
    scene_labels = defaultdict(list)
    for idx, row in enumerate(dataset.rows):
        scene = row["source_scene"]
        scene_indices[scene].append(idx)
        scene_labels[scene].append(float(row["label"]))

    scene_mean_label = {s: sum(v) / len(v) for s, v in scene_labels.items()}
    sorted_scenes = sorted(scene_mean_label, key=lambda s: scene_mean_label[s])
    n_scenes = len(sorted_scenes)

    # Bin scenes into quartiles by mean concentration
    strata = defaultdict(list)
    for i, scene in enumerate(sorted_scenes):
        bin_idx = min(i * N_STRATA // n_scenes, N_STRATA - 1)
        strata[bin_idx].append(scene)

    train_scenes, val_scenes, test_scenes = [], [], []
    rng = random.Random(seed)
    for bin_scenes in strata.values():
        bin_scenes = bin_scenes.copy()
        rng.shuffle(bin_scenes)
        n = len(bin_scenes)
        train_end = int(n * TRAIN)
        val_end = int(n * (TRAIN + VAL))
        train_scenes.extend(bin_scenes[:train_end])
        val_scenes.extend(bin_scenes[train_end:val_end])
        test_scenes.extend(bin_scenes[val_end:])

    train_idx = [idx for scene in train_scenes for idx in scene_indices[scene]]
    val_idx = [idx for scene in val_scenes for idx in scene_indices[scene]]
    test_idx = [idx for scene in test_scenes for idx in scene_indices[scene]]

    logger.info(
        "Split: %d scenes / %d patches (train), %d scenes / %d patches (val), %d scenes / %d patches (test)",
        len(train_scenes),
        len(train_idx),
        len(val_scenes),
        len(val_idx),
        len(test_scenes),
        len(test_idx),
    )

    return (
        Subset(dataset, train_idx),
        Subset(dataset, val_idx),
        Subset(dataset, test_idx),
    )
