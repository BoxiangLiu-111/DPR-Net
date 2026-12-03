from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


SUPPORTED = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def list_images(folder: Path) -> list[str]:
    return sorted(
        path.name for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED
    )


def load_tensor(path: Path) -> torch.Tensor:
    array = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array.transpose(2, 0, 1).copy())


class TrainPairDataset(Dataset):
    def __init__(self, nafnet_dir: Path, gt_dir: Path, horizontal_flip: bool = True):
        self.nafnet_dir = Path(nafnet_dir)
        self.gt_dir = Path(gt_dir)
        self.names = list_images(self.nafnet_dir)
        if self.names != list_images(self.gt_dir):
            raise RuntimeError("Training proxy NAFNet/GT file names do not match")
        self.horizontal_flip = bool(horizontal_flip)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        restored = load_tensor(self.nafnet_dir / name)
        target = load_tensor(self.gt_dir / name)
        if self.horizontal_flip and random.random() < 0.5:
            restored = torch.flip(restored, dims=(2,))
            target = torch.flip(target, dims=(2,))
        return restored, target, name


class ValidationProxyDataset(Dataset):
    def __init__(self, predict_dir: Path, eval_nafnet_dir: Path, eval_gt_dir: Path):
        self.predict_dir = Path(predict_dir)
        self.eval_nafnet_dir = Path(eval_nafnet_dir)
        self.eval_gt_dir = Path(eval_gt_dir)
        self.names = list_images(self.predict_dir)
        if self.names != list_images(self.eval_nafnet_dir):
            raise RuntimeError("Validation predictor/evaluation NAFNet names do not match")
        if self.names != list_images(self.eval_gt_dir):
            raise RuntimeError("Validation predictor/GT names do not match")

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        return (
            load_tensor(self.predict_dir / name),
            load_tensor(self.eval_nafnet_dir / name),
            load_tensor(self.eval_gt_dir / name),
            name,
        )

