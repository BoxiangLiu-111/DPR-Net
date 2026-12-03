from __future__ import annotations

import argparse

import csv

import json

import shutil

import sys

import time

from pathlib import Path

import numpy as np

from PIL import Image, ImageDraw

import torch

from torch import nn

from torch.cuda.amp import GradScaler, autocast

from torch.optim import AdamW

from torch.optim.lr_scheduler import CosineAnnealingLR

from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT))

from photometric.dataset import TrainPairDataset, ValidationProxyDataset

from photometric.metrics import calculate_psnr, calculate_ssim, tensor_to_u8

from photometric.model import GlobalCurveNet

from photometric.utils import atomic_torch_save, ensure_dirs, load_config, save_json, set_seed

def append_csv(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)

def trim_iteration_log(path: Path, maximum_step: int) -> None:
    """Remove unfinished-epoch rows before resuming from latest.pth."""
    if not path.exists():
        return
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    rows = [row for row in rows if int(row["global_step"]) <= maximum_step]
    if not rows:
        path.unlink()
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

def read_numeric_column(path: Path, column: str) -> list[float]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return [float(row[column]) for row in csv.DictReader(handle)]

def moving_average(values: list[float], window: int = 20) -> list[float]:
    if not values:
        return []
    result = []
    running = 0.0
    for index, value in enumerate(values):
        running += value
        if index >= window:
            running -= values[index - window]
        result.append(running / min(index + 1, window))
    return result

def draw_loss_curve(iteration_csv: Path, epoch_csv: Path, output_path: Path) -> None:
    """Draw loss curves with Pillow so no matplotlib dependency is required."""
    iteration_values = read_numeric_column(iteration_csv, "mse")
    epoch_values = read_numeric_column(epoch_csv, "train_mse")
    if not iteration_values or not epoch_values:
        return
    width, height = 1200, 700
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((25, 18), "Training MSE loss", fill="black")

    def panel(box, values, color, title):
        left, top, right, bottom = box
        draw.rectangle(box, outline=(40, 40, 40), width=2)
        minimum, maximum = min(values), max(values)
        if maximum - minimum < 1e-12:
            maximum = minimum + 1e-12
        for fraction in (0.25, 0.5, 0.75):
            y = top + fraction * (bottom - top)
            draw.line((left, y, right, y), fill=(225, 225, 225), width=1)
        points = []
        denominator = max(1, len(values) - 1)
        for index, value in enumerate(values):
            x = left + index / denominator * (right - left)
            y = bottom - (value - minimum) / (maximum - minimum) * (bottom - top)
            points.append((x, y))
        if len(points) == 1:
            x, y = points[0]
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
        else:
            draw.line(points, fill=color, width=3)
        draw.text((left, top - 24), title, fill="black")
        draw.text((left + 5, top + 5), f"max {maximum:.8f}", fill=(80, 80, 80))
        draw.text((left + 5, bottom - 20), f"min {minimum:.8f}", fill=(80, 80, 80))
        draw.text((right - 180, top + 5), f"last {values[-1]:.8f}", fill=color)

    panel((70, 75, 1130, 340), moving_average(iteration_values, 20), (42, 105, 190),
          "Iteration loss (moving average, window=20)")
    panel((70, 400, 1130, 665), epoch_values, (200, 70, 45), "Epoch mean loss")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)

def validate(model, loader, device, amp_enabled, epoch, per_image_csv):
    model.eval()
    rows = []
    for predict_image, eval_image, target, names in loader:
        predict_image = predict_image.to(device, non_blocking=True)
        eval_image = eval_image.to(device, non_blocking=True)
        with autocast(enabled=amp_enabled):
            knots = model.predict_knots(predict_image)
            corrected = model.apply_knots(eval_image, knots)
        for index, name in enumerate(names):
            corrected_u8 = tensor_to_u8(corrected[index])
            baseline_u8 = tensor_to_u8(eval_image[index])
            target_u8 = tensor_to_u8(target[index])
            corrected_psnr = calculate_psnr(corrected_u8, target_u8)
            corrected_ssim = calculate_ssim(corrected_u8, target_u8)
            baseline_psnr = calculate_psnr(baseline_u8, target_u8)
            baseline_ssim = calculate_ssim(baseline_u8, target_u8)
            row = {
                "epoch": epoch,
                "image": name,
                "baseline_psnr": baseline_psnr,
                "corrected_psnr": corrected_psnr,
                "delta_psnr": corrected_psnr - baseline_psnr,
                "baseline_ssim": baseline_ssim,
                "corrected_ssim": corrected_ssim,
                "delta_ssim": corrected_ssim - baseline_ssim,
            }
            for knot_index, value in enumerate(knots[index].float().cpu().tolist()):
                row[f"knot_{knot_index}"] = value
            rows.append(row)
    with per_image_csv.open("a", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        if per_image_csv.stat().st_size == 0:
            writer.writeheader()
        writer.writerows(rows)
    return {
        "baseline_psnr": float(np.mean([row["baseline_psnr"] for row in rows])),
        "corrected_psnr": float(np.mean([row["corrected_psnr"] for row in rows])),
        "delta_psnr": float(np.mean([row["delta_psnr"] for row in rows])),
        "psnr_win_rate": float(np.mean([row["delta_psnr"] > 0 for row in rows])),
        "baseline_ssim": float(np.mean([row["baseline_ssim"] for row in rows])),
        "corrected_ssim": float(np.mean([row["corrected_ssim"] for row in rows])),
        "delta_ssim": float(np.mean([row["delta_ssim"] for row in rows])),
    }

def save_top_candidate(payload, score, epoch, checkpoint_root, top_records, top_k):
    qualifies = len(top_records) < top_k or score > min(x["score"] for x in top_records)
    if not qualifies:
        return top_records
    path = checkpoint_root / f"proxy_top_epoch_{epoch:03d}.pth"
    atomic_torch_save(payload, path)
    top_records.append({"epoch": epoch, "score": score, "path": str(path)})
    top_records.sort(key=lambda item: item["score"], reverse=True)
    while len(top_records) > top_k:
        removed = top_records.pop()
        removed_path = Path(removed["path"])
        if removed_path.exists():
            removed_path.unlink()
    save_json(top_records, checkpoint_root / "top3_proxy.json")
    return top_records
