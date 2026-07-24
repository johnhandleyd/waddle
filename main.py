import logging

from data_processing.augment import AugmentedSubset

from dataset.dataset import SeaIceDataset
from dataset.split import split_data
from model import resnet
from model.loss_weights import compute_bin_weights
from model.resnet import CHECKPOINT_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)


dataset = SeaIceDataset()

train, val, test = split_data(dataset=dataset)
bin_edges, bin_weights = compute_bin_weights(train)
train = AugmentedSubset(train)  # only training data gets flipped/rotated

model = resnet.ResNet18MS()
model.train_loop(
    train_data=train,
    val_data=val,
    batch_size=32,
    num_epoch=100,
    bin_edges=bin_edges,
    bin_weights=bin_weights,
)

model.load(CHECKPOINT_DIR / "best.pth")
model.test(test, batch_size=32)
