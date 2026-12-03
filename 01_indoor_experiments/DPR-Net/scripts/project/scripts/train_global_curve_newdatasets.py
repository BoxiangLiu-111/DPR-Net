from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from photometric.dataset import TrainPairDataset, ValidationProxyDataset
from photometric.metrics import calculate_psnr, calculate_ssim, tensor_to_u8
from photometric.model import GlobalCurveNet
from photometric.scene_metrics import summarize_by_scene
from photometric.utils import atomic_torch_save, ensure_dirs, load_config, set_seed
from train_global_curve import (
    append_csv,
    draw_loss_curve,
    save_top_candidate,
    trim_iteration_log,
)


@torch.inference_mode()
def validate(model, loader, device, amp_enabled, epoch, per_image_csv, scene_ranges):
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
            row = {
                "epoch": epoch,
                "image": name,
                "baseline_psnr": calculate_psnr(baseline_u8, target_u8),
                "corrected_psnr": calculate_psnr(corrected_u8, target_u8),
                "baseline_ssim": calculate_ssim(baseline_u8, target_u8),
                "corrected_ssim": calculate_ssim(corrected_u8, target_u8),
            }
            row["delta_psnr"] = row["corrected_psnr"] - row["baseline_psnr"]
            row["delta_ssim"] = row["corrected_ssim"] - row["baseline_ssim"]
            for knot_index, value in enumerate(knots[index].float().cpu().tolist()):
                row[f"knot_{knot_index}"] = value
            rows.append(row)

    metric_keys = (
        "baseline_psnr", "corrected_psnr", "delta_psnr",
        "baseline_ssim", "corrected_ssim", "delta_ssim",
    )
    per_scene, macro = summarize_by_scene(rows, scene_ranges, metric_keys)
    with per_image_csv.open("a", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        if per_image_csv.stat().st_size == 0:
            writer.writeheader()
        writer.writerows(rows)
    image_mean = {
        key: float(np.mean([row[key] for row in rows])) for key in metric_keys
    }
    return {
        **image_mean,
        "psnr_win_rate": float(np.mean([row["delta_psnr"] > 0 for row in rows])),
        "scene_macro_baseline_psnr": macro["baseline_psnr"],
        "scene_macro_corrected_psnr": macro["corrected_psnr"],
        "scene_macro_delta_psnr": macro["delta_psnr"],
        "scene_macro_baseline_ssim": macro["baseline_ssim"],
        "scene_macro_corrected_ssim": macro["corrected_ssim"],
        "scene_macro_delta_ssim": macro["delta_ssim"],
        "per_scene": per_scene,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=PROJECT / "global_curve_newdatasets.yml"
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    paths, data, model_cfg, train_cfg = (
        config["paths"], config["data"], config["model"], config["train"]
    )
    val_cfg = config["validation"]
    if val_cfg.get("selection_metric") != "scene_macro_psnr":
        raise ValueError("This script requires validation.selection_metric=scene_macro_psnr")
    scene_ranges = val_cfg["scene_ranges"]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda")
    set_seed(int(train_cfg["seed"]))
    proxy_root = Path(paths["proxy_root"])
    checkpoint_root = Path(paths["checkpoint_root"])
    log_root = Path(paths["log_root"])
    ensure_dirs(checkpoint_root, log_root)
    if not (proxy_root / "manifest.json").exists():
        raise RuntimeError(
            "Proxy data is missing. Run scripts/build_proxy_data.py --rebuild first."
        )

    train_dataset = TrainPairDataset(
        proxy_root / "train" / "nafnet",
        proxy_root / "train" / "gt",
        horizontal_flip=bool(data["horizontal_flip"]),
    )
    val_dataset = ValidationProxyDataset(
        proxy_root / "val" / "predict_nafnet",
        proxy_root / "val" / "eval_nafnet",
        proxy_root / "val" / "eval_gt",
    )
    if len(train_dataset) != int(data["expected_train_count"]):
        raise RuntimeError(f"Expected {data['expected_train_count']} train pairs, got {len(train_dataset)}")
    if len(val_dataset) != int(data["expected_val_count"]):
        raise RuntimeError(f"Expected {data['expected_val_count']} val pairs, got {len(val_dataset)}")
    workers = int(train_cfg["num_workers"])
    train_loader = DataLoader(
        train_dataset, batch_size=int(train_cfg["batch_size"]), shuffle=True,
        num_workers=workers, pin_memory=True, persistent_workers=workers > 0,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=True
    )
    model = GlobalCurveNet(
        channels=tuple(model_cfg["channels"]),
        curve_nodes=int(model_cfg["curve_nodes"]),
        max_curve_delta=float(model_cfg["max_curve_delta"]),
    ).to(device)
    optimizer = AdamW(
        model.parameters(), lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    scheduler = CosineAnnealingLR(
        optimizer, T_max=int(train_cfg["epochs"]),
        eta_min=float(train_cfg["minimum_learning_rate"]),
    )
    amp_enabled = bool(train_cfg["amp"])
    scaler = GradScaler(enabled=amp_enabled)
    criterion = nn.MSELoss()
    start_epoch, global_step = 1, 0
    best_score = float("-inf")
    epochs_without_improvement = 0
    top_records = []
    latest_path = checkpoint_root / "latest.pth"
    if args.resume:
        if not latest_path.exists():
            raise FileNotFoundError(f"Cannot resume; missing {latest_path}")
        checkpoint = torch.load(latest_path, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        global_step = int(checkpoint.get("global_step", 0))
        best_score = float(checkpoint["best_score"])
        epochs_without_improvement = int(checkpoint["epochs_without_improvement"])
        top_records = checkpoint.get("top_records", [])

    history_path = log_root / "epoch_history.csv"
    iteration_loss_path = log_root / "loss_history.csv"
    epoch_loss_path = log_root / "epoch_loss.csv"
    loss_curve_path = log_root / "loss_curve.png"
    per_image_csv = log_root / "validation_per_image.csv"
    if not args.resume:
        for path in (history_path, iteration_loss_path, epoch_loss_path,
                     loss_curve_path, per_image_csv):
            if path.exists():
                path.unlink()
        per_image_csv.touch()
        for old in checkpoint_root.glob("proxy_top_epoch_*.pth"):
            old.unlink()
    else:
        trim_iteration_log(iteration_loss_path, global_step)

    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Train/val: {len(train_dataset)}/{len(val_dataset)}")
    print("Checkpoint selection: validation scene-macro PSNR")
    started = time.time()
    for epoch in range(start_epoch, int(train_cfg["epochs"]) + 1):
        model.train()
        epoch_loss, sample_count = 0.0, 0
        for batch_index, (restored, target, _) in enumerate(train_loader, 1):
            restored = restored.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=amp_enabled):
                corrected, _ = model(restored)
                loss = criterion(corrected, target)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(train_cfg["gradient_clip"])
            )
            scaler.step(optimizer)
            scaler.update()
            global_step += 1
            append_csv(iteration_loss_path, {
                "global_step": global_step, "epoch": epoch, "batch": batch_index,
                "mse": float(loss.item()),
                "learning_rate": optimizer.param_groups[0]["lr"],
            })
            epoch_loss += float(loss.item()) * restored.shape[0]
            sample_count += restored.shape[0]
        scheduler.step()
        train_loss = epoch_loss / sample_count
        metrics = validate(
            model, val_loader, device, amp_enabled, epoch, per_image_csv, scene_ranges
        )
        current_score = metrics["scene_macro_corrected_psnr"]
        improved = current_score > best_score + 1e-8
        if improved:
            best_score = current_score
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        payload = {
            "epoch": epoch, "global_step": global_step, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(), "best_score": best_score,
            "epochs_without_improvement": epochs_without_improvement,
            "top_records": top_records, "config": config, "validation": metrics,
            "selection_metric": "scene_macro_corrected_psnr",
        }
        top_records = save_top_candidate(
            payload, current_score, epoch, checkpoint_root, top_records,
            int(train_cfg["top_k"]),
        )
        payload["top_records"] = top_records
        atomic_torch_save(payload, latest_path)
        flat_metrics = {key: value for key, value in metrics.items() if key != "per_scene"}
        append_csv(history_path, {
            "epoch": epoch, "train_mse": train_loss,
            "learning_rate": optimizer.param_groups[0]["lr"],
            **flat_metrics, "best_scene_macro_psnr": best_score,
        })
        append_csv(epoch_loss_path, {"epoch": epoch, "train_mse": train_loss})
        draw_loss_curve(iteration_loss_path, epoch_loss_path, loss_curve_path)
        print(
            f"Epoch {epoch:02d}: loss={train_loss:.8f}, "
            f"image PSNR={metrics['corrected_psnr']:.4f} "
            f"({metrics['delta_psnr']:+.4f}), "
            f"scene-macro PSNR={metrics['scene_macro_corrected_psnr']:.4f} "
            f"({metrics['scene_macro_delta_psnr']:+.4f}), "
            f"SSIM={metrics['corrected_ssim']:.6f}, wins={metrics['psnr_win_rate']:.1%}"
        )
        if epochs_without_improvement >= int(train_cfg["early_stopping_patience"]):
            print(f"Early stopping after {epochs_without_improvement} unimproved epochs")
            break
    print(f"Training finished in {(time.time() - started) / 60:.1f} minutes")
    print(f"Top checkpoints: {checkpoint_root / 'top3_proxy.json'}")


if __name__ == "__main__":
    main()
