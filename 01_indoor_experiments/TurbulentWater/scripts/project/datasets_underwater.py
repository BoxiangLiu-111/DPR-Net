import random
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def collect_pairs(input_dir, target_dir):
    input_dir = Path(input_dir)
    target_dir = Path(target_dir)
    if not input_dir.is_dir() or not target_dir.is_dir():
        raise FileNotFoundError(
            f'Paired dataset directories not found: {input_dir}, {target_dir}')

    inputs = {p.name: p for p in input_dir.iterdir()
              if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES}
    targets = {p.name: p for p in target_dir.iterdir()
               if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES}
    missing_target = sorted(set(inputs) - set(targets))
    missing_input = sorted(set(targets) - set(inputs))
    if missing_target or missing_input:
        raise RuntimeError(
            'Input/target filenames are not identical. '
            f'Missing targets: {missing_target[:5]}; '
            f'missing inputs: {missing_input[:5]}')
    if not inputs:
        raise RuntimeError(f'No paired images found in {input_dir}.')
    return [(inputs[name], targets[name]) for name in sorted(inputs)]


def read_rgb_float(path):
    with Image.open(path) as image:
        return np.asarray(image.convert('RGB'), dtype=np.float32) / 255.0


class UnderwaterPairedDataset(Dataset):
    """Strict same-name paired data with aligned crop/flip augmentation."""

    def __init__(self, input_dir, target_dir, patch_size=None,
                 horizontal_flip=False):
        self.pairs = collect_pairs(input_dir, target_dir)
        self.patch_size = patch_size
        self.horizontal_flip = horizontal_flip

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        input_path, target_path = self.pairs[index]
        input_image = read_rgb_float(input_path)
        target_image = read_rgb_float(target_path)
        if input_image.shape != target_image.shape:
            raise RuntimeError(
                f'Pair shape mismatch for {input_path.name}: '
                f'{input_image.shape} vs {target_image.shape}')

        if self.patch_size is not None:
            height, width = input_image.shape[:2]
            size = int(self.patch_size)
            if height < size or width < size:
                raise RuntimeError(
                    f'{input_path.name} is {width}x{height}, smaller than '
                    f'the requested {size}x{size} training patch.')
            top = random.randint(0, height - size)
            left = random.randint(0, width - size)
            input_image = input_image[top:top + size, left:left + size]
            target_image = target_image[top:top + size, left:left + size]

        if self.horizontal_flip and random.random() < 0.5:
            input_image = np.flip(input_image, axis=1)
            target_image = np.flip(target_image, axis=1)

        input_tensor = torch.from_numpy(
            np.ascontiguousarray(input_image.transpose(2, 0, 1)))
        target_tensor = torch.from_numpy(
            np.ascontiguousarray(target_image.transpose(2, 0, 1)))
        # The official TurbulentWater network trains in [-1, 1].
        return input_tensor.mul(2.0).sub(1.0), \
            target_tensor.mul(2.0).sub(1.0), input_path.name
