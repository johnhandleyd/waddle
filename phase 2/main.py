import logging

from augment import AugmentedSubset
from dataset import SeaIceDataset
from model import resnet
from model.resnet import CHECKPOINT_DIR
from split import split_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)


dataset = SeaIceDataset()

train, val, test = split_data(dataset=dataset)
train = AugmentedSubset(train)  # only training data gets flipped/rotated

model = resnet.ResNet18MS()
model.train_loop(train_data=train, val_data=val, batch_size=32, num_epoch=100)

model.load(CHECKPOINT_DIR / "best.pth")
model.test(test, batch_size=32)
