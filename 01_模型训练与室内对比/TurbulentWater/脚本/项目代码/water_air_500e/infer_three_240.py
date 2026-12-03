"""Restore the fixed 240 test inputs with a validation-selected checkpoint.

The inference path matches each model's 4K tiled validation path. No test
target is read here; metrics are computed separately by evaluate_restored_240.py.
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from evaluate_restored_240 import selected_names


def import_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_bgr(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Cannot read {path}")
    if image.shape != (2880, 3840, 3):
        raise ValueError(f"Unexpected input dimensions: {path}: {image.shape}")
    return image


def write_bgr(path: Path, image: np.ndarray):
    if image.shape != (2880, 3840, 3) or image.dtype != np.uint8:
        raise ValueError(f"Invalid restored image: {path}")
    ok, encoded = cv2.imencode('.png', image)
    if not ok:
        raise RuntimeError(f"Cannot encode {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded.tofile(str(path))


def positions(length, tile, stride):
    values = list(range(0, length - tile + 1, stride))
    if values[-1] != length - tile:
        values.append(length - tile)
    return values


@torch.inference_mode()
def restormer_tiled(model, image_bgr, device, tile, overlap):
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
    tensor = tensor.unsqueeze(0).float().div_(255).to(device)
    height, width = tensor.shape[-2:]
    output = torch.zeros((1, 3, height, width), dtype=torch.float32, device=device)
    weights = torch.zeros((1, 1, height, width), dtype=torch.float32, device=device)
    axis = torch.ones(tile, device=device, dtype=torch.float32)
    ramp = torch.linspace(1e-3, 1.0, overlap, device=device)
    axis[:overlap], axis[-overlap:] = ramp, ramp.flip(0)
    window = (axis[:, None] * axis[None, :])[None, None]
    for top in positions(height, tile, tile - overlap):
        for left in positions(width, tile, tile - overlap):
            patch = tensor[:, :, top:top + tile, left:left + tile]
            with torch.cuda.amp.autocast():
                prediction = model(patch)
                if isinstance(prediction, (tuple, list)):
                    prediction = prediction[-1]
            output[:, :, top:top + tile, left:left + tile] += prediction.float() * window
            weights[:, :, top:top + tile, left:left + tile] += window
    result = (output / weights.clamp_min(1e-6)).clamp(0, 1)
    rgb_uint8 = result[0].mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    return cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['NDR', 'Restormer', 'TurbulentWater'], required=True)
    parser.add_argument('--model-root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--test-code-root', type=Path,
                        default=Path(__file__).resolve().parent / 'legacy_test_code')
    parser.add_argument('--dataset-root', type=Path,
                        default=Path("D:/water - air" if os.name == "nt" else "/root/autodl-tmp/water - air"))
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU is required')
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    device = torch.device('cuda:0')
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    val = config['val'] if args.model != 'TurbulentWater' else config['validation']
    if args.model == 'NDR':
        val = config['val']
    tile, overlap = int(val['tile_size']), int(val['tile_overlap'])
    if (tile, overlap) != (1024, 128):
        raise ValueError('This fixed test protocol requires 1024/128 tiles')
    sys.path.insert(0, str(args.test_code_root.resolve()))
    sys.path.insert(0, str(args.model_root.resolve()))
    os.environ['WATER_AIR_MODEL_ROOT'] = str(args.model_root.resolve())
    script = import_file('legacy_inference', args.test_code_root / f'test_{args.model}_10scenes.py')
    if script.MODEL_ROOT.resolve() != args.model_root.resolve():
        raise RuntimeError('Imported model root differs from requested root')
    script.MODEL_ROOT = args.model_root
    script.WEIGHTS_PATH = args.checkpoint
    if args.model == 'Restormer':
        script.ARCH_PATH = args.model_root / 'basicsr/models/archs/restormer_arch.py'
    model = script.build_model(device)
    model.eval()
    train_script = None
    if args.model in ('NDR', 'TurbulentWater'):
        train_script = import_file('model_training_helpers',
                                   args.model_root / 'train_underwater_500e.py')
    names = selected_names(args.dataset_root)
    for index, name in enumerate(names, 1):
        image = read_bgr(args.dataset_root / 'test/input' / name)
        if args.model == 'NDR':
            restored = train_script.safe_tiled_restore(
                model, image.astype(np.float32) / 255, device, tile, overlap,
                int(val['min_tile_size']), bool(val['use_amp']), logging.getLogger(__name__))
            restored = np.rint(np.clip(restored, 0, 1) * 255).astype(np.uint8)
        elif args.model == 'TurbulentWater':
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
            restored = train_script.safe_tiled_restore(model, rgb, device, val)
            restored = cv2.cvtColor(np.rint(np.clip(restored, 0, 1) * 255).astype(np.uint8),
                                     cv2.COLOR_RGB2BGR)
        else:
            actual_tile = tile
            while True:
                try:
                    restored = restormer_tiled(
                        model, image, device, actual_tile,
                        min(overlap, actual_tile // 4))
                    break
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if actual_tile <= int(val['min_tile_size']):
                        raise
                    actual_tile = max(int(val['min_tile_size']), actual_tile // 2)
                    print(f'Restormer OOM; retrying tile={actual_tile}', flush=True)
        write_bgr(args.output_dir / name, restored)
        print(f'[{index}/240] {name}', flush=True)


if __name__ == '__main__':
    main()
