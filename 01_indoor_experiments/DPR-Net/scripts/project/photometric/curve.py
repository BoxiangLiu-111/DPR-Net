from __future__ import annotations

import numpy as np
import torch


def rgb_to_luma_residual(rgb: torch.Tensor):
    """Split RGB into BT.601 luma and an exactly reversible color residual."""
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    residual = rgb - y
    return y, residual


def luma_residual_to_rgb(y: torch.Tensor, residual: torch.Tensor):
    return (y + residual).clamp(0.0, 1.0)


def apply_piecewise_curve(y: torch.Tensor, knots: torch.Tensor) -> torch.Tensor:
    """Apply per-image piecewise-linear curves to Y [B,1,H,W]."""
    batch, _, height, width = y.shape
    segments = knots.shape[1] - 1
    position = y.clamp(0.0, 1.0) * segments
    lower = torch.floor(position).long().clamp(0, segments - 1)
    fraction = position - lower.to(position.dtype)
    flat_lower = lower.view(batch, -1)
    y0 = torch.gather(knots, 1, flat_lower).view(batch, 1, height, width)
    y1 = torch.gather(knots, 1, flat_lower + 1).view(batch, 1, height, width)
    return y0 * (1.0 - fraction) + y1 * fraction


def apply_curve_rgb(rgb: torch.Tensor, knots: torch.Tensor) -> torch.Tensor:
    y, residual = rgb_to_luma_residual(rgb)
    adjusted_y = apply_piecewise_curve(y, knots)
    return luma_residual_to_rgb(adjusted_y, residual)


def apply_curve_numpy(rgb_u8: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Full-resolution CPU curve application matching the torch implementation."""
    rgb = rgb_u8.astype(np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    residual = rgb - y[..., None]
    x = np.linspace(0.0, 1.0, len(knots), dtype=np.float32)
    adjusted = np.interp(y, x, knots).astype(np.float32)
    output = np.clip(adjusted[..., None] + residual, 0.0, 1.0)
    return np.clip(np.rint(output * 255.0), 0, 255).astype(np.uint8)
