from __future__ import annotations

import argparse
import csv
import os
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from photometric.curve import apply_curve_numpy
from photometric.dataset import list_images
from photometric.scene_metrics import summarize_by_scene
from photometric.utils import load_config, read_rgb_u8, save_json, save_rgb_u8
from test_10scenes import (
    METRICS,
    import_common,
    load_model,
    make_comparison,
    metric_row,
    resize_predictor,
    save_comparison_excel,
)


def save_scene_csv(path: Path, baseline_scene: dict, corrected_scene: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["scene", "count"]
    for key, display, _ in METRICS:
        fields.extend([f"NAFNet_{display}", f"CNN_{display}"])
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for scene in baseline_scene:
            row = {"scene": scene, "count": baseline_scene[scene]["count"]}
            for key, display, _ in METRICS:
                row[f"NAFNet_{display}"] = baseline_scene[scene][key]
                row[f"CNN_{display}"] = corrected_scene[scene][key]
            writer.writerow(row)


def select_test_names(test: dict, config_path: Path) -> list[str]:
    folders = [Path(test[key]) for key in ("input_dir", "gt_dir", "baseline_dir")]
    file_sets = [set(list_images(folder)) for folder in folders]
    manifest = test.get("manifest")
    if manifest:
        manifest_path = config_path.resolve().parent / manifest
        with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        names = [row["ImageName"] for row in rows]
        expected_scenes = {
            f"{number:04d}.png": scene
            for scene, (start, end) in test["scene_ranges"].items()
            for number in range(int(start), int(end) + 1)
        }
        if len(set(names)) != len(names) or {
            row["ImageName"]: row["Scene"] for row in rows
        } != expected_scenes:
            raise ValueError(f"Test manifest and scene ranges differ: {manifest_path}")
        for folder, available in zip(folders, file_sets):
            missing = sorted(set(names) - available)
            if missing:
                raise FileNotFoundError(f"{folder}: missing {len(missing)} test files: {missing[:5]}")
    else:
        if file_sets[0] != file_sets[1] or file_sets[0] != file_sets[2]:
            raise RuntimeError("Input, baseline and GT file names do not match")
        names = sorted(file_sets[0])
    expected_count = int(test["expected_count"])
    if len(names) != expected_count:
        raise RuntimeError(f"Expected {expected_count} test pairs, found {len(names)}")
    return names


def main() -> None:
    parser = argparse.ArgumentParser()
    default_config = "global_curve_test240_local.yml" if os.name == "nt" else "global_curve_newdatasets.yml"
    parser.add_argument("--config", type=Path, default=PROJECT / default_config)
    args = parser.parse_args()
    config = load_config(args.config)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for curve prediction and LPIPS-Alex")
    device = torch.device("cuda")
    paths = config["paths"]
    test = config["test_10scenes"]
    input_dir = Path(test["input_dir"])
    gt_dir = Path(test["gt_dir"])
    baseline_dir = Path(test["baseline_dir"])
    output_dir = Path(test["output_dir"])
    restored_dir = output_dir / "restored"
    comparison_dir = output_dir / "comparisons"
    names = select_test_names(test, args.config)
    restored_dir.mkdir(parents=True, exist_ok=True)
    comparison_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(paths["checkpoint_root"]) / "best_fullres.pth"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing best checkpoint: {checkpoint_path}")
    model, checkpoint = load_model(config, checkpoint_path, device)
    predict_size = (
        int(config["data"]["val_predict_width"]),
        int(config["data"]["val_predict_height"]),
    )
    curve_records = {}
    print(f"Best checkpoint epoch: {checkpoint['epoch']}")
    print(f"Generating {len(names)} corrected full-resolution images")
    with torch.inference_mode():
        for index, name in enumerate(names, 1):
            input_u8 = read_rgb_u8(input_dir / name)
            baseline_u8 = read_rgb_u8(baseline_dir / name)
            target_u8 = read_rgb_u8(gt_dir / name)
            if input_u8.shape != baseline_u8.shape or baseline_u8.shape != target_u8.shape:
                raise RuntimeError(f"Shape mismatch for {name}")
            predictor = resize_predictor(baseline_u8, predict_size).to(device)
            knots = model.predict_knots(predictor)[0].float().cpu().numpy()
            corrected_u8 = apply_curve_numpy(baseline_u8, knots)
            save_rgb_u8(corrected_u8, restored_dir / name)
            make_comparison(
                comparison_dir / f"{Path(name).stem}_comparison.jpg",
                [
                    ("Input", input_u8),
                    ("NAFNet-9600", baseline_u8),
                    ("CNN photometric", corrected_u8),
                    ("GT", target_u8),
                ],
            )
            curve_records[name] = [float(value) for value in knots]
            if index % 10 == 0 or index == len(names):
                print(f"  generated {index}/{len(names)}: {name}", flush=True)
    save_json(curve_records, output_dir / "curve_knots.json")

    print("Computing the common six metrics for baseline and corrected images")
    common = import_common(Path(paths["six_metric_common"]))
    lpips_model = (
        common.lpips.LPIPS(net="alex", version="0.1", verbose=False)
        .to(device).eval()
    )
    baseline_rows, corrected_rows = [], []
    for index, name in enumerate(names, 1):
        target = common.read_color_image(gt_dir / name)
        baseline = common.read_color_image(baseline_dir / name)
        corrected = common.read_color_image(restored_dir / name)
        baseline_rows.append(
            metric_row(common, name, baseline, target, lpips_model, device)
        )
        corrected_rows.append(
            metric_row(common, name, corrected, target, lpips_model, device)
        )
        if index % 10 == 0 or index == len(names):
            print(f"  metrics {index}/{len(names)}: {name}", flush=True)

    common.save_metrics_excel(
        baseline_rows, output_dir / "NAFNet_net_g_9600_metrics.xlsx"
    )
    common.save_metrics_excel(
        corrected_rows, output_dir / "CNN_photometric_metrics.xlsx"
    )
    save_comparison_excel(
        common, baseline_rows, corrected_rows,
        output_dir / "NAFNet_vs_CNN_photometric.xlsx",
    )

    keys = tuple(key for key, _, _ in METRICS)
    baseline_scene, baseline_macro = summarize_by_scene(
        baseline_rows, test["scene_ranges"], keys
    )
    corrected_scene, corrected_macro = summarize_by_scene(
        corrected_rows, test["scene_ranges"], keys
    )
    save_scene_csv(
        output_dir / "scene_metrics.csv", baseline_scene, corrected_scene
    )
    image_mean_baseline = {
        key: float(np.mean([row[key] for row in baseline_rows])) for key in keys
    }
    image_mean_corrected = {
        key: float(np.mean([row[key] for row in corrected_rows])) for key in keys
    }
    summary = {
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "image_count": len(names),
        "image_mean": {
            "baseline": image_mean_baseline,
            "corrected": image_mean_corrected,
        },
        "scene_macro": {
            "baseline": baseline_macro,
            "corrected": corrected_macro,
        },
        "per_scene": {
            "baseline": baseline_scene,
            "corrected": corrected_scene,
        },
    }
    save_json(summary, output_dir / "summary.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"PASS: new-dataset test written to {output_dir}")


if __name__ == "__main__":
    main()
