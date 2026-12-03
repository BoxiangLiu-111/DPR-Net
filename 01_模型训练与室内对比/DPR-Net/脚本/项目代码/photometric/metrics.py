from __future__ import annotations

import math

import numpy as np
from skimage.metrics import structural_similarity
import torch


def tensor_to_u8(tensor: torch.Tensor) -> np.ndarray:
    array = tensor.detach().clamp(0.0, 1.0).cpu().numpy().transpose(1, 2, 0)
    return np.clip(np.rint(array * 255.0), 0, 255).astype(np.uint8)


def calculate_psnr(prediction: np.ndarray, target: np.ndarray) -> float:
    mse = float(
        np.mean((prediction.astype(np.float64) - target.astype(np.float64)) ** 2)
    )
    return float("inf") if mse == 0.0 else 10.0 * math.log10(255.0 ** 2 / mse)


def calculate_ssim(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(
        structural_similarity(
            prediction,
            target,
            data_range=255,
            channel_axis=2,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
            win_size=11,
            K1=0.01,
            K2=0.03,
        )
    )

