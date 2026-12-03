from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from photometric.dataset import list_images
from photometric.scene_metrics import summarize_by_scene
from photometric.utils import load_config, save_json
from validate_fullres import (
    evaluate_checkpoint,
    load_model,
    save_best_outputs,
    write_csv,
)


METRIC_KEYS = (
    "baseline_psnr",
    "corrected_psnr",
    "delta_psnr",
    "baseline_ssim",
    "corrected_ssim",
    "delta_ssim",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=PROJECT / "global_curve_newdatasets.yml"
    )
    args = parser.parse_args()
    config = load_config(args.config)
    if config["validation"].get("selection_metric") != "scene_macro_psnr":
        raise ValueError("This script requires scene_macro_psnr selection")

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda")
    paths, data = config["paths"], config["data"]
    scene_ranges = config["validation"]["scene_ranges"]
    checkpoint_root = Path(paths["checkpoint_root"])
    top_path = checkpoint_root / "top3_proxy.json"
    if not top_path.exists():
        raise FileNotFoundError(f"Missing {top_path}; train the model first")
    records = json.loads(top_path.read_text(encoding="utf-8"))
    records = records[: int(config["validation"]["fullres_top_k"])]
    nafnet_dir, gt_dir = Path(paths["val_nafnet"]), Path(paths["val_gt"])
    names = list_images(nafnet_dir)
    if names != list_images(gt_dir):
        raise RuntimeError("Full-resolution validation names do not match")
    if len(names) != int(data["expected_val_count"]):
        raise RuntimeError(
            f"Expected {data['expected_val_count']} validation pairs, got {len(names)}"
        )
    predict_size = (int(data["val_predict_width"]), int(data["val_predict_height"]))
    result_root = Path(paths["result_root"]) / "fullres_validation"
    result_root.mkdir(parents=True, exist_ok=True)
    evaluated = []

    for record in records:
        checkpoint_path = Path(record["path"])
        print(f"Evaluating {checkpoint_path.name}")
        model, checkpoint = load_model(checkpoint_path, config, device)
        rows, summary = evaluate_checkpoint(
            model, names, nafnet_dir, gt_dir, predict_size, device
        )
        per_scene, macro = summarize_by_scene(rows, scene_ranges, METRIC_KEYS)
        summary.update({
            "epoch": int(checkpoint["epoch"]),
            "checkpoint": str(checkpoint_path),
            "scene_macro_baseline_psnr": macro["baseline_psnr"],
            "scene_macro_corrected_psnr": macro["corrected_psnr"],
            "scene_macro_delta_psnr": macro["delta_psnr"],
            "scene_macro_baseline_ssim": macro["baseline_ssim"],
            "scene_macro_corrected_ssim": macro["corrected_ssim"],
            "scene_macro_delta_ssim": macro["delta_ssim"],
            "per_scene": per_scene,
        })
        write_csv(result_root / f"epoch_{checkpoint['epoch']:03d}.csv", rows)
        evaluated.append(summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))

    evaluated.sort(
        key=lambda item: item["scene_macro_corrected_psnr"], reverse=True
    )
    best = evaluated[0]
    best_checkpoint = Path(best["checkpoint"])
    best_path = checkpoint_root / "best_fullres.pth"
    shutil.copy2(best_checkpoint, best_path)
    save_json(
        {
            "selection_metric": "scene_macro_corrected_psnr",
            "candidates": evaluated,
            "best": best,
            "best_checkpoint": str(best_path),
        },
        result_root / "summary.json",
    )
    print(
        f"Saving best full-resolution outputs from epoch {best['epoch']} "
        f"(scene-macro PSNR={best['scene_macro_corrected_psnr']:.4f})"
    )
    best_model, _ = load_model(best_checkpoint, config, device)
    save_best_outputs(
        best_model, names, nafnet_dir, gt_dir, predict_size, device,
        result_root / "best",
    )
    print(f"PASS: best checkpoint copied to {best_path}")


if __name__ == "__main__":
    main()
