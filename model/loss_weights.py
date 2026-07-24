import numpy as np
from torch.utils.data import Subset

WEIGHT_MIN, WEIGHT_MAX = 0.2, 5.0  # cap so rare bins don't destabilise training


def compute_bin_weights(
    train_data: Subset, n_bins: int = 10
) -> tuple[np.ndarray, np.ndarray]:
    """Return (bin_edges, weights) for inverse-frequency loss reweighting.

    weights[b] scales the loss for any training sample whose label falls in
    bin b, so that every bin contributes roughly equal total gradient mass
    over an epoch regardless of how many samples it actually has. Computed
    from the training split only (labels pulled straight from the raw CSV
    rows, not through __getitem__, so this doesn't load/normalise patches).
    """
    labels = []
    for idx in train_data.indices:
        datarow = train_data.dataset.rows[idx]
        labels.append(float(datarow["label"]) / 100.0)
    labels = np.array(labels, dtype=np.float32)

    count = len(labels)
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bins = np.digitize(labels, bin_edges[1:-1])  # values in [0, n_bins - 1]

    bin_counts = np.bincount(bins, minlength=n_bins)
    bin_counts = np.maximum(bin_counts, 1)  # avoid divide-by-zero for empty bins

    weights = count / (n_bins * bin_counts)
    weights = np.clip(weights, WEIGHT_MIN, WEIGHT_MAX)

    return bin_edges, weights
