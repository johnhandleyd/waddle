import logging
from pathlib import Path

import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader, Subset
from torchvision.models.resnet import BasicBlock, ResNet
from tqdm import tqdm

logger = logging.getLogger(__name__)

CHECKPOINT_DIR = Path(__file__).parent.parent / "data" / "checkpoints" / "checkpoints"


class ResNet18MS(ResNet):
    def __init__(self):
        super().__init__(BasicBlock, [2, 2, 2, 2])

        self.conv1 = nn.Conv2d(13, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.fc = nn.Linear(512, 10)

        self.loss_fn = nn.CrossEntropyLoss()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)
        self.optimizer = Adam(self.parameters(), lr=1e-4)

    def train_loop(
        self,
        train_data: Subset,
        val_data: Subset,
        batch_size: int,
        num_epoch: int,
        load_from_checkpoint: bool = True,
    ):
        train_dataloader = DataLoader(
            dataset=train_data, batch_size=batch_size, shuffle=True
        )
        self.train()

        for step in range(num_epoch):
            pbar = tqdm(
                train_dataloader, desc=f"Epoch {step + 1}/{num_epoch}", unit="batch"
            )
            for X, y in pbar:
                X, y = X.to(self.device), y.to(self.device)
                pred = self(X)
                loss = self.loss_fn(pred, y)

                loss.backward()
                self.optimizer.step()
                self.optimizer.zero_grad()

                pbar.set_postfix(loss=f"{loss.item():.4f}")

            self.validate(val_data, batch_size)
            self.train()
            self.save(CHECKPOINT_DIR / f"epoch_{step + 1}.pth")

    def validate(self, val_data: Subset, batch_size: int):
        val_dataloader = DataLoader(
            dataset=val_data, batch_size=batch_size, shuffle=False
        )
        size = len(val_dataloader.dataset)
        num_batches = len(val_dataloader)
        val_loss, correct = 0, 0

        self.eval()
        with torch.no_grad():
            for X, y in val_dataloader:
                X, y = X.to(self.device), y.to(self.device)
                pred = self(X)
                val_loss += self.loss_fn(pred, y).item()
                correct += (pred.argmax(1) == y).type(torch.float).sum().item()

        val_loss /= num_batches
        correct /= size
        logger.info("Val - Accuracy: %.1f%%, Avg loss: %.6f", 100 * correct, val_loss)

    def test(self, test_data: Subset, batch_size):
        self.eval()

        test_dataloader = DataLoader(
            dataset=test_data, batch_size=batch_size, shuffle=False
        )
        size = len(test_dataloader.dataset)
        num_batches = len(test_dataloader)
        test_loss, correct = 0, 0

        with torch.no_grad():
            for X, y in test_dataloader:
                X, y = X.to(self.device), y.to(self.device)
                pred = self(X)
                test_loss += self.loss_fn(pred, y).item()
                correct += (pred.argmax(1) == y).type(torch.float).sum().item()
        test_loss /= num_batches
        correct /= size
        logger.info("Test - Accuracy: %.1f%%, Avg loss: %.6f", 100 * correct, test_loss)

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)
        logger.info("Checkpoint saved → %s", path)
