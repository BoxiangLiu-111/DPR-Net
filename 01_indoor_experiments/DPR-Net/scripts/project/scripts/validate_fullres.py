from __future__ import annotations

import argparse

import csv

import json

import shutil

import sys

from pathlib import Path

import numpy as np

from PIL import Image, ImageDraw

import torch

PROJECT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT))

from photometric.curve import apply_curve_numpy

from photometric.dataset import list_images, load_tensor

from photometric.metrics import calculate_psnr, calculate_ssim

from photometric.model import GlobalCurveNet

from photometric.utils import load_config, read_rgb_u8, save_json, save_rgb_u8

def resize_predictor(rgb_u8: np.ndarray, size: tuple[int, int]) -> torch.Tensor:
    image = Image.fromarray(rgb_u8).resize(size, Image.Resampling.LANCZOS)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array.transpose(2, 0, 1).copy()).unsqueeze(0)

def load_model(checkpoint_path: Path, config: dict, device):
    model_cfg = config["model"]
    model = GlobalCurveNet(
        channels=tuple(model_cfg["channels"]),
        curve_nodes=int(model_cfg["curve_nodes"]),
        max_curve_delta=float(model_cfg["max_curve_delta"]),
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint

def evaluate_checkpoint(model, names, nafnet_dir, gt_dir, predict_size, device):
    rows = []
    for index, name in enumerate(names, 1):
        restored_u8 = read_rgb_u8(nafnet_dir / name)
        target_u8 = read_rgb_u8(gt_dir / name)
        predictor = resize_predictor(restored_u8, predict_size).to(device)
        knots = model.predict_knots(predictor)[0].float().cpu().numpy()
        corrected_u8 = apply_curve_numpy(restored_u8, knots)
        base_psnr = calculate_psnr(restored_u8, target_u8)
        base_ssim = calculate_ssim(restored_u8, target_u8)
        psnr = calculate_psnr(corrected_u8, target_u8)
        ssim = calculate_ssim(corrected_u8, target_u8)
        row = {
            "image": name,
            "baseline_psnr": base_psnr,
            "corrected_psnr": psnr,
            "delta_psnr": psnr - base_psnr,
            "baseline_ssim": base_ssim,
            "corrected_ssim": ssim,
            "delta_ssim": ssim - base_ssim,
        }
        for knot_index, value in enumerate(knots.tolist()):
            row[f"knot_{knot_index}"] = value
        rows.append(row)
        if index % 10 == 0 or index == len(names):
            print(f"  {index}/{len(names)}", flush=True)
    summary = {
        "baseline_psnr": float(np.mean([x["baseline_psnr"] for x in rows])),
        "corrected_psnr": float(np.mean([x["corrected_psnr"] for x in rows])),
        "delta_psnr": float(np.mean([x["delta_psnr"] for x in rows])),
        "median_delta_psnr": float(np.median([x["delta_psnr"] for x in rows])),
        "psnr_win_count": int(sum(x["delta_psnr"] > 0 for x in rows)),
        "psnr_win_rate": float(np.mean([x["delta_psnr"] > 0 for x in rows])),
        "baseline_ssim": float(np.mean([x["baseline_ssim"] for x in rows])),
        "corrected_ssim": float(np.mean([x["corrected_ssim"] for x in rows])),
        "delta_ssim": float(np.mean([x["delta_ssim"] for x in rows])),
    }
    return rows, summary

def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

def save_best_outputs(model, names, nafnet_dir, gt_dir, predict_size, device, output_dir):
    restored_dir = output_dir / "restored"
    comparison_dir = output_dir / "comparisons"
    restored_dir.mkdir(parents=True, exist_ok=True)
    comparison_dir.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for index, name in enumerate(names, 1):
            restored_u8 = read_rgb_u8(nafnet_dir / name)
            target_u8 = read_rgb_u8(gt_dir / name)
            predictor = resize_predictor(restored_u8, predict_size).to(device)
            knots = model.predict_knots(predictor)[0].float().cpu().numpy()
            corrected_u8 = apply_curve_numpy(restored_u8, knots)
            save_rgb_u8(corrected_u8, restored_dir / name)
            images = []
            for label, array in (("NAFNet", restored_u8), ("Corrected", corrected_u8), ("GT", target_u8)):
                image = Image.fromarray(array)
                image.thumbnail((480, 360), Image.Resampling.LANCZOS)
                images.append((label, image.copy()))
            canvas = Image.new("RGB", (1440, 395), "white")
            draw = ImageDraw.Draw(canvas)
            for col, (label, image) in enumerate(images):
                x = col * 480 + (480 - image.width) // 2
                canvas.paste(image, (x, 35 + (360 - image.height) // 2))
                draw.text((col * 480 + 8, 10), label, fill="black")
            canvas.save(comparison_dir / f"{Path(name).stem}.jpg", quality=94)
            if index % 10 == 0 or index == len(names):
                print(f"  saved {index}/{len(names)}", flush=True)
