from __future__ import annotations

import argparse

import importlib.util

import json

import sys

from pathlib import Path

import numpy as np

from PIL import Image, ImageDraw

import torch

PROJECT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT))

from photometric.curve import apply_curve_numpy

from photometric.dataset import list_images

from photometric.model import GlobalCurveNet

from photometric.utils import load_config, read_rgb_u8, save_json, save_rgb_u8

METRICS = (
    ("psnr", "PSNR_dB", "higher"),
    ("ssim", "SSIM", "higher"),
    ("ambe_gt", "AMBE-GT", "lower"),
    ("mae_y", "MAE-Y", "lower"),
    ("lpips", "LPIPS_Alex", "lower"),
    ("ciede2000", "CIEDE2000", "lower"),
)

def import_common(path: Path):
    spec = importlib.util.spec_from_file_location("existing_six_metric_common", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import common metric module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def resize_predictor(rgb_u8: np.ndarray, size: tuple[int, int]) -> torch.Tensor:
    image = Image.fromarray(rgb_u8).resize(size, Image.Resampling.LANCZOS)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array.transpose(2, 0, 1).copy()).unsqueeze(0)

def make_comparison(path: Path, items: list[tuple[str, np.ndarray]]) -> None:
    cell_width, cell_height, header = 480, 360, 35
    canvas = Image.new("RGB", (cell_width * len(items), cell_height + header), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (label, array) in enumerate(items):
        image = Image.fromarray(array)
        image.thumbnail((cell_width, cell_height), Image.Resampling.LANCZOS)
        x = index * cell_width + (cell_width - image.width) // 2
        y = header + (cell_height - image.height) // 2
        canvas.paste(image, (x, y))
        draw.text((index * cell_width + 8, 10), label, fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, quality=94)

def load_model(config: dict, checkpoint_path: Path, device: torch.device):
    model_config = config["model"]
    model = GlobalCurveNet(
        channels=tuple(model_config["channels"]),
        curve_nodes=int(model_config["curve_nodes"]),
        max_curve_delta=float(model_config["max_curve_delta"]),
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint

def metric_row(common, image_name, restored, target, lpips_model, device):
    return {
        "image_name": image_name,
        **{k:v for k,v in common.brightness(restored[...,::-1],target[...,::-1]).items() if k in ("ambe_gt","mae_y")},
        "psnr": common.calculate_psnr(restored, target),
        "ssim": common.calculate_ssim(restored, target),
        "lpips": common.calculate_lpips(restored, target, lpips_model, device),
        "ciede2000": common.calculate_ciede2000(restored, target),
    }

def improvement(metric_key: str, baseline: float, corrected: float) -> float:
    return baseline - corrected if metric_key in {"lpips", "ciede2000"} else corrected - baseline

def style_header(common, sheet, row: int = 1):
    fill = common.PatternFill("solid", fgColor="1F4E78")
    for cell in sheet[row]:
        cell.fill = fill
        cell.font = common.Font(color="FFFFFF", bold=True)
        cell.alignment = common.Alignment(horizontal="center", vertical="center")

def save_comparison_excel(common, baseline_rows, corrected_rows, output_path: Path):
    baseline_by_name = {row["image_name"]: row for row in baseline_rows}
    corrected_by_name = {row["image_name"]: row for row in corrected_rows}
    workbook = common.Workbook()
    detail = workbook.active
    detail.title = "Per-Image Comparison"
    headers = ["Image_Name"]
    for _, display, _ in METRICS:
        headers.extend([f"NAFNet_{display}", f"CNN_{display}", f"Improvement_{display}"])
    detail.append(headers)
    for name in sorted(baseline_by_name):
        baseline = baseline_by_name[name]
        corrected = corrected_by_name[name]
        values = [name]
        for key, _, _ in METRICS:
            values.extend(
                [baseline[key], corrected[key], improvement(key, baseline[key], corrected[key])]
            )
        detail.append(values)
    style_header(common, detail)
    detail.freeze_panes = "A2"
    detail.auto_filter.ref = f"A1:{common.get_column_letter(len(headers))}{len(baseline_rows)+1}"
    detail.column_dimensions["A"].width = 18
    for column in range(2, len(headers) + 1):
        detail.column_dimensions[common.get_column_letter(column)].width = 18
        for row in range(2, len(baseline_rows) + 2):
            detail.cell(row, column).number_format = "0.0000"
    detail.sheet_view.showGridLines = False

    summary = workbook.create_sheet("Mean Metrics")
    summary.append(["Metric", "Better_Direction", "NAFNet_Mean", "CNN_Mean", "Improvement"])
    for key, display, direction in METRICS:
        baseline_mean = float(np.mean([row[key] for row in baseline_rows]))
        corrected_mean = float(np.mean([row[key] for row in corrected_rows]))
        summary.append(
            [display, direction, baseline_mean, corrected_mean,
             improvement(key, baseline_mean, corrected_mean)]
        )
    style_header(common, summary)
    summary.freeze_panes = "A2"
    for column, width in enumerate((18, 18, 18, 18, 18), 1):
        summary.column_dimensions[common.get_column_letter(column)].width = width
    for row in range(2, 8):
        for column in range(3, 6):
            summary.cell(row, column).number_format = "0.0000"
    summary.sheet_view.showGridLines = False
    output_path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(str(output_path))
