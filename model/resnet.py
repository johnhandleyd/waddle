import logging
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader, Subset
from torchvision.models.resnet import BasicBlock, ResNet
from tqdm import tqdm

from .early import EarlyStopper

logger = logging.getLogger(__name__)

CHECKPOINT_DIR = Path(__file__).parent.parent / "data" / "checkpoints" / "checkpoints"


class ResNet18MS(ResNet):
    def __init__(self):
        super().__init__(BasicBlock, [2, 2, 2, 2])

        self.conv1 = nn.Conv2d(10, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.fc = nn.Linear(512, 1)

        self.loss_fn = nn.MSELoss()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)
        self.optimizer = Adam(self.parameters(), lr=1e-4, weight_decay=1e-4)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=5
        )

    def forward(self, x):
        # Labels are scaled to [0, 1] (see SeaIceDataset) — sigmoid keeps
        # predictions in that same range instead of letting the raw linear
        # output extrapolate past 0% or 100% concentration.
        return torch.sigmoid(super().forward(x))

    def train_loop(
        self,
        train_data: Subset,
        val_data: Subset,
        batch_size: int,
        num_epoch: int,
        bin_edges: np.linspace = None,
        bin_weights: np.array = None,
        load_from_checkpoint: bool = True,
    ):
        train_dataloader = DataLoader(
            dataset=train_data, batch_size=batch_size, shuffle=True
        )
        self.train()
        best_mae = float("inf")

        bin_edges_t = torch.tensor(
            bin_edges[1:-1], dtype=torch.float32, device=self.device
        )
        bin_weights_t = torch.tensor(
            bin_weights, dtype=torch.float32, device=self.device
        )
        early_stopper = EarlyStopper(patience=num_epoch, min_delta=0.002)

        for step in range(num_epoch):
            pbar = tqdm(
                train_dataloader, desc=f"Epoch {step + 1}/{num_epoch}", unit="batch"
            )
            for X, y in pbar:
                X, y = X.to(self.device), y.to(self.device)
                pred = self(X).squeeze(1)
                sample_bins = torch.bucketize(y, bin_edges_t)
                sample_weights = bin_weights_t[sample_bins]
                loss = (sample_weights * (pred - y) ** 2).mean()

                loss.backward()
                self.optimizer.step()
                self.optimizer.zero_grad()

                pbar.set_postfix(loss=f"{loss.item():.4f}")

            val_loss, mae = self.validate(val_data, batch_size)
            lr_before = self.optimizer.param_groups[0]["lr"]
            self.scheduler.step(val_loss)
            lr_after = self.optimizer.param_groups[0]["lr"]
            if lr_after < lr_before:
                logger.info("Learning rate reduced: %.2e -> %.2e", lr_before, lr_after)
            self.train()
            self.save(CHECKPOINT_DIR / f"epoch_{step + 1}.pth")

            if mae < best_mae:
                best_mae = mae
                self.save(CHECKPOINT_DIR / "best.pth")
                logger.info("New best checkpoint (MAE: %.2f%%)", 100 * mae)
            if early_stopper.early_stop(val_loss):
                logger.info("Early stopping at epoch %s", step + 1)
                break

    def validate(self, val_data: Subset, batch_size: int):
        val_dataloader = DataLoader(
            dataset=val_data, batch_size=batch_size, shuffle=False
        )
        size = len(val_dataloader.dataset)
        num_batches = len(val_dataloader)
        val_loss, mae_sum = 0, 0

        self.eval()
        with torch.no_grad():
            for X, y in val_dataloader:
                X, y = X.to(self.device), y.to(self.device)
                pred = self(X).squeeze(1)
                val_loss += self.loss_fn(pred, y).item()
                mae_sum += (pred - y).abs().sum().item()

        val_loss /= num_batches
        mae = mae_sum / size
        logger.info("Val - MAE: %.2f%%, Avg loss: %.6f", 100 * mae, val_loss)
        return val_loss, mae

    def test(self, test_data: Subset, batch_size):
        self.eval()

        test_dataloader = DataLoader(
            dataset=test_data, batch_size=batch_size, shuffle=False
        )
        size = len(test_dataloader.dataset)
        num_batches = len(test_dataloader)
        test_loss, mae_sum = 0, 0

        with torch.no_grad():
            for X, y in test_dataloader:
                X, y = X.to(self.device), y.to(self.device)
                pred = self(X).squeeze(1)
                test_loss += self.loss_fn(pred, y).item()
                mae_sum += (pred - y).abs().sum().item()
        test_loss /= num_batches
        mae = mae_sum / size
        logger.info("Test - MAE: %.2f%%, Avg loss: %.6f", 100 * mae, test_loss)

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)
        logger.info("Checkpoint saved → %s", path)

    def load(self, path: Path):
        self.load_state_dict(torch.load(path, map_location=self.device))
        logger.info("Checkpoint loaded ← %s", path)
