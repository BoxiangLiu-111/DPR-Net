from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


VARIANTS = {"gamma", "direct_rgb"}


class ConvBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(output_channels, output_channels, 3, stride=1, padding=1),
            nn.GELU(),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.body(image)


def _piecewise(values: torch.Tensor, knots: torch.Tensor) -> torch.Tensor:
    batch = values.shape[0]
    segments = knots.shape[1] - 1
    position = values.clamp(0, 1) * segments
    lower = torch.floor(position).long().clamp(0, segments - 1)
    fraction = position - lower.to(position.dtype)
    y0 = torch.gather(knots, 1, lower.reshape(batch, -1)).reshape_as(values)
    y1 = torch.gather(knots, 1, (lower + 1).reshape(batch, -1)).reshape_as(values)
    return y0 + fraction * (y1 - y0)


def _luma(image: torch.Tensor) -> torch.Tensor:
    return 0.299 * image[:, 0:1] + 0.587 * image[:, 1:2] + 0.114 * image[:, 2:3]


class AblationModel(nn.Module):
    """Original CGPCM encoder, changing only the named ablation component."""

    def __init__(self, variant: str, channels=(16, 32, 64, 128),
                 curve_nodes: int = 8, max_curve_delta: float = 0.10):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant: {variant}")
        if curve_nodes != 8:
            raise ValueError("This protocol fixes the CGPCM curve at 8 nodes")
        if not 0 < max_curve_delta < 1:
            raise ValueError("max_curve_delta must lie in (0,1)")
        self.variant = variant
        self.curve_nodes = curve_nodes
        self.max_curve_delta = float(max_curve_delta)
        blocks = []
        in_channels = 3
        for out_channels in channels:
            blocks.append(ConvBlock(in_channels, out_channels))
            in_channels = out_channels
        self.encoder = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        outputs = 1 if variant == "gamma" else 7
        self.head = nn.Sequential(nn.Linear(channels[-1], 64), nn.GELU(), nn.Linear(64, outputs))
        final = self.head[-1]
        nn.init.zeros_(final.weight)
        nn.init.constant_(final.bias, 0.0 if variant == "gamma"
                          else math.log(math.expm1(1.0)))

    def predict_parameters(self, image: torch.Tensor) -> torch.Tensor:
        raw = self.head(self.pool(self.encoder(image)).flatten(1))
        if self.variant == "gamma":
            # A positive image-specific exponent. The curve is contracted to
            # the same maximum distance from identity as Full CGPCM.
            return raw.clamp(-math.log(4), math.log(4)).exp()
        identity = torch.linspace(0, 1, self.curve_nodes, device=image.device,
                                  dtype=image.dtype).unsqueeze(0)
        increments = F.softplus(raw) + 1e-6
        cumulative = torch.cumsum(increments, dim=1)
        zeros = torch.zeros(cumulative.shape[0], 1, device=image.device, dtype=image.dtype)
        curve = torch.cat((zeros, cumulative), dim=1)
        curve = curve / curve[:, -1:].clamp_min(1e-12)
        deviation = (curve - identity).abs().amax(dim=1, keepdim=True)
        scale = (self.max_curve_delta / deviation.clamp_min(1e-12)).clamp(max=1)
        return identity + scale * (curve - identity)

    def _map(self, values: torch.Tensor, parameters: torch.Tensor) -> torch.Tensor:
        if self.variant != "gamma":
            return _piecewise(values, parameters)
        gamma = parameters.reshape(-1, 1, 1, 1)
        # Analytic maximum of |x**gamma - x| on [0,1].
        safe_difference = torch.where((gamma - 1).abs() < 1e-5,
                                      torch.ones_like(gamma), gamma - 1)
        extremum = gamma.pow(-1 / safe_difference)
        maximum = (extremum.pow(gamma) - extremum).abs()
        scale = (self.max_curve_delta / maximum.clamp_min(1e-12)).clamp(max=1)
        v = values.clamp(0, 1)
        return v + scale * (v.pow(gamma) - v)

    def apply_parameters(self, image: torch.Tensor, parameters: torch.Tensor) -> torch.Tensor:
        if self.variant == "direct_rgb":
            return self._map(image, parameters).clamp(0, 1)
        luminance = _luma(image)
        adjusted = self._map(luminance, parameters)
        return (image + adjusted - luminance).clamp(0, 1)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        parameters = self.predict_parameters(image)
        return self.apply_parameters(image, parameters), parameters

    def apply_numpy(self, image_u8: np.ndarray, parameters: np.ndarray) -> np.ndarray:
        image = image_u8.astype(np.float32) / 255.0
        if self.variant == "gamma":
            gamma = float(parameters[0])
            if abs(gamma - 1) < 1e-6:
                scale = 1.0
            else:
                x = gamma ** (-1 / (gamma - 1))
                scale = min(1.0, self.max_curve_delta / max(abs(x ** gamma - x), 1e-12))
            mapping = lambda v: v + scale * (np.power(v, gamma) - v)
        else:
            x = np.linspace(0, 1, len(parameters), dtype=np.float32)
            mapping = lambda v: np.interp(v, x, parameters).astype(np.float32)
        if self.variant == "direct_rgb":
            result = mapping(image)
        else:
            luminance = 0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]
            result = image + (mapping(luminance) - luminance)[..., None]
        return np.clip(np.rint(np.clip(result, 0, 1) * 255), 0, 255).astype(np.uint8)
