import logging
from pathlib import Path

from dataset.eurosat import EuroSAT

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)

from dataset.split import split_data
from model import resnet

ROOT = Path(__file__).parent
dataset = EuroSAT(root_dir=ROOT / "data" / "EuroSAT_MS")

train, val, test = split_data(dataset=dataset)

model = resnet.ResNet18MS()
model.train_loop(train_data=train, val_data=val, batch_size=64, num_epoch=5)
model.test(test, batch_size=64)
