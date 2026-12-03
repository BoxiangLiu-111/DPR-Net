from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from .curve import apply_curve_rgb


def inverse_softplus(value: float) -> float:
    return math.log(math.expm1(value))


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1),
            nn.GELU(),
        )

    def forward(self, x):
        return self.body(x)


class GlobalCurveNet(nn.Module):
    """Predict one bounded monotonic luminance curve from a NAFNet image."""

    def __init__(
        self,
        channels=(16, 32, 64, 128),
        curve_nodes: int = 8,
        max_curve_delta: float = 0.10,
    ):
        super().__init__()
        if curve_nodes < 3:
            raise ValueError("curve_nodes must be at least 3")
        self.curve_nodes = int(curve_nodes)
        self.max_curve_delta = float(max_curve_delta)
        blocks = []
        in_channels = 3
        for out_channels in channels:
            blocks.append(ConvBlock(in_channels, out_channels))
            in_channels = out_channels
        self.encoder = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Linear(channels[-1], 64),
            nn.GELU(),
            nn.Linear(64, curve_nodes - 1),
        )
        final = self.head[-1]
        nn.init.zeros_(final.weight)
        nn.init.constant_(final.bias, inverse_softplus(1.0))

    def predict_knots(self, image: torch.Tensor) -> torch.Tensor:
        feature = self.encoder(image)
        feature = self.pool(feature).flatten(1)
        raw_increments = self.head(feature)
        increments = F.softplus(raw_increments) + 1e-6
        cumulative = torch.cumsum(increments, dim=1)
        zeros = torch.zeros(
            cumulative.shape[0], 1, device=cumulative.device, dtype=cumulative.dtype
        )
        base_curve = torch.cat((zeros, cumulative), dim=1)
        base_curve = base_curve / base_curve[:, -1:].clamp_min(1e-12)

        identity = torch.linspace(
            0.0,
            1.0,
            self.curve_nodes,
            device=image.device,
            dtype=image.dtype,
        ).unsqueeze(0)
        maximum_deviation = (base_curve - identity).abs().amax(dim=1, keepdim=True)
        scale = torch.clamp(
            self.max_curve_delta / maximum_deviation.clamp_min(1e-12), max=1.0
        )
        knots = identity + scale * (base_curve - identity)
        return knots

    def apply_knots(self, image: torch.Tensor, knots: torch.Tensor) -> torch.Tensor:
        return apply_curve_rgb(image, knots)

    def forward(self, image: torch.Tensor):
        knots = self.predict_knots(image)
        corrected = self.apply_knots(image, knots)
        return corrected, knots

