import os
import random
import rasterio
import numpy as np
import torch

from pathlib import Path
from dataset.models import Image
from typing import List
from torch.utils.data import Dataset

from utils.stats import get_stats


class EuroSAT(Dataset):
    def __init__(self, root_dir):
        self.dataset: List[Image] = []
        self.cache_path: Path = Path(__file__).parent.parent / "data" / "cache" / "stats.npz"

        self.mean: float = 0.0
        self.std: float = 0.0

        class_lst = os.listdir(root_dir)
        mapping = {class_: i for i, class_ in enumerate(sorted(class_lst))}
        
        for dirpath, _, filenames in os.walk(root_dir):
            if filenames:
                for name in filenames:
                    file_path = os.path.join(dirpath, name)
                    class_: str = str(os.path.basename(dirpath))
                    img: Image = Image(
                        path=file_path, 
                        class_int=mapping[class_],
                        class_str=class_
                                )
                    self.dataset.append(img)
                    
        self.mean, self.std = get_stats(self.dataset, self.cache_path)
        
    
    def __len__(self) -> int:
        return len(self.dataset)
    
    def __getitem__(self, idx):
        img_info = self.dataset[idx]

        with rasterio.open(img_info.path) as src:
            img_array = src.read().astype(np.float32)   # shape is (bands, pixels, pixels) (13, 64, 64)

        img_tensor = torch.from_numpy(img_array)

        mean = torch.tensor(self.mean, dtype=torch.float32).view(-1, 1, 1)
        std = torch.tensor(self.std, dtype=torch.float32).view(-1, 1, 1)
        img_tensor = (img_tensor - mean) / std

        label = img_info.class_int

        return img_tensor, label

                
    def print_sample(self, n: int = 5):
        for i, dp in enumerate(self.dataset[:n]):
            print(f"Sample {i}: {dp}")
    
    def fetch_sample(self):
        sample_n = random.randrange(0, self.__len__())

        return self.dataset[sample_n]
