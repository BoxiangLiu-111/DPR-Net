"""Five inference adapters. Original source and checkpoints stay external."""
from __future__ import annotations

import importlib
import importlib.util
import logging
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_weights(path, key, prefixes=("module.",)):
    # User-owned trusted checkpoints only; old PyTorch needs pickle loading.
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    state = checkpoint
    if key:
        for component in key.split("."):
            state = state[component]
    if not isinstance(state, dict) or not state or not all(torch.is_tensor(v) for v in state.values()):
        raise ValueError(f"Explicit checkpoint_key={key!r} does not identify a tensor state_dict: {path}")
    cleaned = {}
    for name, value in state.items():
        for prefix in prefixes:
            while name.startswith(prefix):
                name = name[len(prefix):]
        if name in cleaned:
            raise ValueError("Checkpoint prefix stripping produced duplicate keys")
        cleaned[name] = value
    return cleaned


def package(name, path):
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module
    return module


def build_nafnet(spec):
    root = Path(spec["root"])
    # Load original architecture without importing training/data/LMDB packages.
    # Only the otherwise unused arch_util logging dependency is shimmed.
    package("basicsr", root / "basicsr")
    package("basicsr.models", root / "basicsr/models")
    package("basicsr.models.archs", root / "basicsr/models/archs")
    util = types.ModuleType("basicsr.utils")
    util.get_root_logger = lambda *args, **kwargs: logging.getLogger("nafnet")
    sys.modules["basicsr.utils"] = util
    arch = importlib.import_module("basicsr.models.archs.NAFNet_arch")
    model = arch.NAFNet(**spec["architecture"])
    model.load_state_dict(load_weights(spec["checkpoint"], spec["checkpoint_key"]), strict=True)
    return model


class AirInference(nn.Module):
    def __init__(self, full):
        super().__init__()
        self.restorer = full.R
        self.query_encoder = full.E.E.encoder_q

    def forward(self, image):
        _, _, inter = self.query_encoder(image)
        return self.restorer(image, inter)


class TurbulentInference(nn.Module):
    def __init__(self, full):
        super().__init__()
        self.warp_net = full.warp_net
        self.color_net = full.color_net
        self.interp = importlib.import_module("Interp")

    def forward(self, image):
        warp = self.warp_net(image) * 10
        warped = self.interp.warp(image, warp[:, 0], warp[:, 1])
        return self.color_net(warped)


def build_network(name, spec, device="cpu"):
    sys.path.insert(0, str(Path(spec["root"]).resolve()))
    metadata = {"adapter": name, "equivalence_max_abs": None}
    if name in {"NAFNet", "Ours"}:
        model = build_nafnet(spec)
    elif name == "AOD-Net":
        original = import_file("aod_source", Path(spec["root"]) / "model.py")
        model = original.AODnet()
        model.load_state_dict(load_weights(spec["checkpoint"], spec["checkpoint_key"]), strict=True)
    elif name == "AirNet":
        original = importlib.import_module("net.model")
        full = original.AirNet(SimpleNamespace(batch_size=spec.get("queue_batch_size", 1)))
        full.load_state_dict(load_weights(spec["checkpoint"], spec["checkpoint_key"]), strict=True)
        full = full.eval().to(device)
        model = AirInference(full).eval()
        test = torch.linspace(0, 1, 3 * 32 * 32, device=device).reshape(1, 3, 32, 32)
        with torch.inference_mode():
            a, b = full(test, test), model(test)
        metadata["equivalence_max_abs"] = float((a-b).abs().max())
        if not torch.allclose(a, b, atol=1e-6, rtol=1e-5):
            raise RuntimeError("AirNet inference-only adapter changed outputs")
        metadata["checkpoint_all_parameters"] = sum(p.numel() for p in full.parameters())
        metadata["deform_backend"] = importlib.import_module("net.deform_conv").DCN_BACKEND
        metadata["excluded_training_only"] = ["E.E.encoder_k", "MoCo queue buffers"]
    elif name == "TurbulentWater":
        networks = importlib.import_module("networks")
        kwargs = dict(weight_X_L1=1., weight_Y_L1=1., weight_Z_L1=1.,
                      weight_Y_VGG=0., weight_Z_VGG=0., weight_Z_Adv=0.,
                      freeze_cc_net=False, freeze_warp_net=False, warp_net=True,
                      color_net=True, warp_net_downsample=3, color_net_downsample=3,
                      color_net_skip=True, dim=32, n_res=8, norm="gn", denormalize=False)
        kwargs.update(spec.get("architecture", {}))
        full = networks.Model(SimpleNamespace(**kwargs))
        weights = load_weights(spec["checkpoint"], spec["checkpoint_key"])
        expected = full.state_dict()
        missing = set(expected) - set(weights)
        if missing:
            raise ValueError(f"TurbulentWater missing inference-constructor state: {sorted(missing)[:8]}")
        extras = set(weights) - set(expected)
        if any(not k.startswith(("vgg.", "discriminator.")) for k in extras):
            raise ValueError(f"Unexpected non-training keys: {sorted(extras)[:8]}")
        full.load_state_dict({k: weights[k] for k in expected}, strict=True)
        full = full.eval().to(device)
        model = TurbulentInference(full).eval()
        test = torch.linspace(-1, 1, 3 * 64 * 64, device=device).reshape(1, 3, 64, 64)
        with torch.inference_mode():
            a, b = full(test, cc=False)[-1], model(test)
        metadata["equivalence_max_abs"] = float((a-b).abs().max())
        if not torch.allclose(a, b, atol=1e-6, rtol=1e-5):
            raise RuntimeError("TurbulentWater inference-only adapter changed outputs")
        metadata["checkpoint_all_parameters"] = sum(p.numel() for p in full.parameters())
        metadata["excluded_training_only"] = ["cc_net (cc=False)", "VGG", "discriminator", "optimizers"]
    else:
        raise ValueError(name)
    return model.eval(), metadata


def positions(length, tile, overlap):
    tile = min(length, tile)
    stride = tile - min(overlap, tile - 1)
    if stride <= 0:
        raise ValueError("Tile stride must be positive")
    result = list(range(0, length - tile + 1, stride))
    if result[-1] != length - tile:
        result.append(length - tile)
    return result


def blend_window(height, width, overlap, device):
    axes = []
    for length in (height, width):
        axis = torch.ones(length, dtype=torch.float32, device=device)
        edge = min(overlap, length // 2)
        if edge:
            ramp = torch.linspace(1e-3, 1, edge, device=device)
            axis[:edge], axis[-edge:] = ramp, ramp.flip(0)
        axes.append(axis)
    return (axes[0][:, None] * axes[1][None, :])[None, None]


class Pipeline:
    def __init__(self, name, spec, settings, device):
        self.name, self.spec, self.settings, self.device = name, spec, settings, torch.device(device)
        self.network, self.metadata = build_network(name, spec, self.device)
        self.network = self.network.to(self.device)
        self.curve = None
        if name == "Ours":
            root = Path(spec["cgpcm"]["root"])
            # Use source GlobalCurveNet + exact CPU mapping, not an approximate reimplementation.
            package("photometric", root / "photometric")
            original = importlib.import_module("photometric.model")
            self.curve_numpy = importlib.import_module("photometric.curve").apply_curve_numpy
            self.curve = original.GlobalCurveNet(**spec["cgpcm"]["architecture"])
            self.curve.load_state_dict(load_weights(spec["cgpcm"]["checkpoint"],
                                                   spec["cgpcm"]["checkpoint_key"]), strict=True)
            self.curve = self.curve.eval().to(self.device)
        for model in self.models():
            model.requires_grad_(False)

    def models(self):
        return [self.network] + ([self.curve] if self.curve is not None else [])

    def parameters(self):
        return sum(p.numel() for model in self.models() for p in model.parameters())

    def tile_forward(self, patch):
        height, width = patch.shape[-2:]
        multiple = self.spec["padding_multiple"]
        ph, pw = (-height) % multiple, (-width) % multiple
        if ph or pw:
            if ph >= height or pw >= width:
                raise ValueError("Image too small for reflection padding")
            patch = F.pad(patch, (0, pw, 0, ph), mode="reflect")
        value = self.network(patch)
        if not torch.is_tensor(value) or value.shape[:2] != (1, 3):
            raise ValueError("Adapter must produce Bx3xHxW")
        return value[:, :, :height, :width].float()

    def predict_curve(self, rgb):
        size = tuple(self.spec["cgpcm"]["proxy_size_wh"])
        resized = np.asarray(Image.fromarray(rgb).resize(size, Image.Resampling.LANCZOS), dtype=np.float32) / 255.
        tensor = torch.from_numpy(resized.transpose(2, 0, 1).copy()).unsqueeze(0).to(self.device)
        return self.curve.predict_knots(tensor)[0].float().cpu().numpy()

    @torch.inference_mode()
    def restore(self, rgb):
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Expected CPU RGB uint8 array")
        tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).unsqueeze(0)
        tensor = tensor.to(self.device).float().div_(255.)
        if self.name == "TurbulentWater":
            tensor = tensor.mul(2).sub(1)
        height, width = rgb.shape[:2]
        tile, overlap = self.settings["tile"], self.settings["overlap"]
        th, tw = min(tile, height), min(tile, width)
        window = blend_window(th, tw, overlap, self.device)
        output = torch.zeros((1, 3, height, width), device=self.device)
        weights = torch.zeros((1, 1, height, width), device=self.device)
        for top in positions(height, tile, overlap):
            for left in positions(width, tile, overlap):
                prediction = self.tile_forward(tensor[:, :, top:top+th, left:left+tw])
                output[:, :, top:top+th, left:left+tw] += prediction * window
                weights[:, :, top:top+th, left:left+tw] += window
        output.div_(weights.clamp_min_(1e-6))
        if self.name == "TurbulentWater":
            output = output.add(1).mul(.5)
        result = output.clamp(0, 1)[0].mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
        if self.curve is not None:
            knots = self.predict_curve(result)
            result = self.curve_numpy(result, knots)
        return result
