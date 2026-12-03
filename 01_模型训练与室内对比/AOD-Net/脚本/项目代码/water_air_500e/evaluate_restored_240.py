"""Evaluate one model's saved full-resolution PNGs on the fixed five scenes.

Run only after validation has selected the model checkpoint. This script never
loads model weights and cannot choose a checkpoint from test results.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch


SCENES = {
    "S03": (100, 154),
    "S14": (699, 779),
    "S17": (888, 950),
    "S20": (1097, 1115),
    "S21": (1116, 1137),
}
EXCLUDED = {"S18": (951, 1011)}
METRICS = ("psnr", "ssim", "lpips", "ciede2000", "ambe_gt", "mae_y")


def scene_for(name: str) -> str | None:
    stem = Path(name).stem
    if not stem.isdigit():
        return None
    number = int(stem)
    matches = [scene for scene, (start, end) in SCENES.items()
               if start <= number <= end]
    if len(matches) > 1:
        raise ValueError(f"Overlapping scene ranges for {name}")
    return matches[0] if matches else None


def selected_names(dataset_root: Path) -> list[str]:
    input_dir, target_dir = dataset_root / "test/input", dataset_root / "test/target"
    inputs = {p.name for p in input_dir.iterdir() if p.is_file()}
    targets = {p.name for p in target_dir.iterdir() if p.is_file()}
    expected = {f"{number:04d}.png" for start, end in SCENES.values()
                for number in range(start, end + 1)}
    excluded = {f"{number:04d}.png" for start, end in EXCLUDED.values()
                for number in range(start, end + 1)}
    if inputs != targets or inputs not in (expected, expected | excluded):
        raise ValueError("Expected the paired formal 240 PNGs or the original 301 PNGs")
    names = sorted(expected)
    return names


def evaluate(dataset_root: Path, restored_dir: Path, output_dir: Path,
             common_path: Path) -> None:
    sys.path.insert(0, str(common_path.parent))
    import test_common_10scenes as common
    import lpips

    names = selected_names(dataset_root)
    missing = [name for name in names if not (restored_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing restored images: {missing[:10]}")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    lpips_model = lpips.LPIPS(net="alex", version="0.1", verbose=False).eval().to(device)
    rows = []
    for index, name in enumerate(names, 1):
        restored = common.read_color_image(restored_dir / name)
        gt = common.read_color_image(dataset_root / "test/target" / name)
        if restored.dtype != np.uint8 or gt.dtype != np.uint8 or restored.shape != gt.shape:
            raise ValueError(f"Invalid restored/target pair: {name}")
        row = {
            "image_name": name,
            "scene": scene_for(name),
            **{k:v for k,v in common.brightness(restored[...,::-1],gt[...,::-1]).items() if k in ("ambe_gt","mae_y")},
            **{k:v for k,v in common.brightness(restored[...,::-1],gt[...,::-1]).items() if k in ("ambe_gt","mae_y")},
            "psnr": common.calculate_psnr(restored, gt),
            "ssim": common.calculate_ssim(restored, gt),
            "lpips": common.calculate_lpips(restored, gt, lpips_model, device),
            "ciede2000": common.calculate_ciede2000(restored, gt),
        }
        rows.append(row)
        print(f"[{index}/240] {name} {row['scene']} PSNR={row['psnr']:.4f}", flush=True)

    by_scene = {
        scene: {metric: float(np.mean([row[metric] for row in rows
                                       if row["scene"] == scene]))
                for metric in METRICS}
        for scene in SCENES
    }
    summary = {
        "dataset_root": str(dataset_root),
        "restored_dir": str(restored_dir),
        "test_image_count": 240,
        "included_scenes": list(SCENES),
        "excluded_scenes": list(EXCLUDED),
        "per_scene": by_scene,
        "scene_macro": {metric: float(np.mean([by_scene[scene][metric]
                                                for scene in SCENES]))
                        for metric in METRICS},
        "image_mean": {metric: float(np.mean([row[metric] for row in rows]))
                       for metric in METRICS},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "per_image.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=["image_name", "scene", *METRICS])
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    common.save_metrics_excel(rows, output_dir / "metrics_240.xlsx")
    print(json.dumps(summary["scene_macro"], ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path,
                        default=Path("D:/water - air" if os.name == "nt" else "/root/autodl-tmp/water - air"))
    parser.add_argument("--restored-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--common-path", type=Path,
                        default=Path(__file__).resolve().parent /
                        'legacy_test_code/test_common_10scenes.py')
    args = parser.parse_args()
    evaluate(args.dataset_root, args.restored_dir, args.output_dir, args.common_path)


if __name__ == "__main__":
    main()
