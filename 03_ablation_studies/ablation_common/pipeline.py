from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from openpyxl import load_workbook
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
import yaml

from .model import AblationModel


EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def names(folder: Path) -> list[str]:
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    return sorted(p.name for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)


def paired_names(left: Path, right: Path, expected: int) -> list[str]:
    a, b = names(left), names(right)
    if a != b:
        raise ValueError(f"Image filenames differ: {left} vs {right}")
    if len(a) != expected:
        raise ValueError(f"Expected {expected} pairs, found {len(a)}: {left}")
    return a


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def resize_and_save(source: Path, target: Path, size: tuple[int, int]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        image.convert("RGB").resize(size, Image.Resampling.LANCZOS).save(target)


def save_json(value, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def load_own_checkpoint(path: Path, device: torch.device) -> dict:
    """Load only checkpoints produced by this experiment across PyTorch versions."""
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError as error:
        if "weights_only" not in str(error):
            raise
        return torch.load(path, map_location=device)


def prepare(config: dict, root: Path) -> None:
    paths, data = config["paths"], config["data"]
    proxy = root / "data" / "proxy_766_166"
    source = {}
    for split in ("train", "val"):
        left, right = Path(paths[f"{split}_nafnet"]), Path(paths[f"{split}_gt"])
        source[split] = paired_names(left, right, int(data[f"{split}_count"]))
    expected_manifest = {
        "train_count": len(source["train"]), "val_count": len(source["val"]),
        "train_names_sha256": hashlib.sha256("\n".join(source["train"]).encode()).hexdigest(),
        "val_names_sha256": hashlib.sha256("\n".join(source["val"]).encode()).hexdigest(),
        "train_size": data["train_size"], "val_predict_size": data["val_predict_size"],
        "val_proxy_size": data["val_proxy_size"],
        "sources": {key: str(Path(value).resolve()) for key, value in paths.items()
                    if key in {"train_nafnet", "train_gt", "val_nafnet", "val_gt"}},
    }
    manifest_path = proxy / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) == expected_manifest:
        print(f"Proxy data already matches the configuration: {proxy}")
        return
    if proxy.exists():
        raise RuntimeError(f"Existing proxy manifest differs: {proxy}. Move it aside before rebuilding.")
    specifications = [
        ("train", "nafnet", "train_nafnet", "train_size"),
        ("train", "gt", "train_gt", "train_size"),
        ("val", "predict_nafnet", "val_nafnet", "val_predict_size"),
        ("val", "eval_nafnet", "val_nafnet", "val_proxy_size"),
        ("val", "eval_gt", "val_gt", "val_proxy_size"),
    ]
    for split, destination, source_key, size_key in specifications:
        size = tuple(int(x) for x in data[size_key])
        for index, name in enumerate(source[split], 1):
            resize_and_save(Path(paths[source_key]) / name,
                            proxy / split / destination / name, size)
            if index % 100 == 0 or index == len(source[split]):
                print(f"{split}/{destination}: {index}/{len(source[split])}", flush=True)
    save_json(expected_manifest, manifest_path)


def image_tensor(path: Path) -> torch.Tensor:
    array = read_rgb(path).astype(np.float32) / 255.0
    return torch.from_numpy(array.transpose(2, 0, 1).copy())


class Pairs(Dataset):
    def __init__(self, left: Path, right: Path, expected: int, flip: bool):
        self.left, self.right = left, right
        self.items = paired_names(left, right, expected)
        self.flip = flip

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        name = self.items[index]
        a, b = image_tensor(self.left / name), image_tensor(self.right / name)
        if self.flip and random.random() < 0.5:
            a, b = a.flip(-1), b.flip(-1)
        return a, b, name


class ValidationPairs(Dataset):
    def __init__(self, root: Path, expected: int):
        self.predict = root / "val" / "predict_nafnet"
        self.eval = root / "val" / "eval_nafnet"
        self.target = root / "val" / "eval_gt"
        self.items = paired_names(self.predict, self.eval, expected)
        if self.items != names(self.target):
            raise ValueError("Validation target filenames differ")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        name = self.items[index]
        return image_tensor(self.predict / name), image_tensor(self.eval / name), image_tensor(self.target / name), name


def scene(name: str, ranges: dict) -> str:
    number = int(Path(name).stem)
    matches = [label for label, (first, last) in ranges.items()
               if int(first) <= number <= int(last)]
    if len(matches) != 1:
        raise ValueError(f"{name} belongs to {len(matches)} scenes: {matches}")
    return matches[0]


def selected_test_names(items: list[str], config: dict) -> list[str]:
    included = config["test_scenes"]
    excluded = config["test_excluded_scenes"]
    combined = {**included, **excluded}
    if len(combined) != len(included) + len(excluded):
        raise ValueError("Included and excluded scene names overlap")
    selected = [name for name in items if scene(name, combined) in included]
    expected = int(config["data"]["test_count"])
    if len(selected) != expected:
        raise ValueError(f"Expected {expected} selected test images, found {len(selected)}")
    return selected


def macro(rows: list[dict], ranges: dict, metrics: tuple[str, ...]) -> dict:
    grouped = {label: [] for label in ranges}
    for row in rows:
        grouped[scene(row["image_name"], ranges)].append(row)
    if any(not group for group in grouped.values()):
        raise ValueError("At least one configured scene has no images")
    return {metric: float(np.mean([np.mean([r[metric] for r in group])
                                   for group in grouped.values()])) for metric in metrics}


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * math.log10(255 ** 2 / mse)


def tensor_u8(tensor: torch.Tensor) -> np.ndarray:
    array = tensor.detach().float().clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
    return np.rint(array * 255).astype(np.uint8)


def append_csv(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_model(variant: str, config: dict, device: torch.device) -> AblationModel:
    m = config["model"]
    return AblationModel(variant, tuple(m["channels"]), int(m["curve_nodes"]),
                         float(m["max_curve_delta"])).to(device)


@torch.inference_mode()
def validate_proxy(model: AblationModel, loader: DataLoader, ranges: dict,
                   device: torch.device) -> tuple[float, list[dict]]:
    model.eval()
    rows = []
    for predictor, restored, target, batch_names in loader:
        predictor, restored = predictor.to(device), restored.to(device)
        parameters = model.predict_parameters(predictor)
        output = model.apply_parameters(restored, parameters)
        for index, name in enumerate(batch_names):
            corrected = tensor_u8(output[index])
            reference = tensor_u8(target[index])
            rows.append({"image_name": name, "psnr": psnr(corrected, reference)})
    return macro(rows, ranges, ("psnr",))["psnr"], rows


def train(config: dict, root: Path, folder: Path, variant: str, resume: bool) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training")
    proxy = root / "data" / "proxy_766_166"
    if not (proxy / "manifest.json").exists():
        raise FileNotFoundError("Proxy data missing; run prepare first")
    c, data = config["train"], config["data"]
    seed = int(c["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda")
    dataset = Pairs(proxy / "train" / "nafnet", proxy / "train" / "gt",
                    int(data["train_count"]), True)
    validation = ValidationPairs(proxy, int(data["val_count"]))
    workers = int(c["num_workers"])
    train_loader = DataLoader(dataset, batch_size=int(c["batch_size"]), shuffle=True,
                              num_workers=workers, pin_memory=True, persistent_workers=workers > 0)
    val_loader = DataLoader(validation, batch_size=1, shuffle=False, num_workers=0)
    model = load_model(variant, config, device)
    optimizer = AdamW(model.parameters(), lr=float(c["learning_rate"]),
                      weight_decay=float(c["weight_decay"]))
    scheduler = CosineAnnealingLR(optimizer, T_max=int(c["epochs"]),
                                  eta_min=float(c["minimum_learning_rate"]))
    amp = bool(c["amp"])
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    checkpoint_dir = folder / "checkpoints"
    log_dir = folder / "logs"
    checkpoint_dir.mkdir(exist_ok=True); log_dir.mkdir(exist_ok=True)
    latest = checkpoint_dir / "latest.pth"
    history = log_dir / "epoch_history.csv"
    candidates = []
    best_score, patience_count, start_epoch = -math.inf, 0, 1
    if resume:
        saved = load_own_checkpoint(latest, device)
        if saved["variant"] != variant:
            raise ValueError("Checkpoint variant differs")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        candidates = saved["candidates"]
        best_score, patience_count = saved["best_score"], saved["patience_count"]
        start_epoch = saved["epoch"] + 1
        if "rng" in saved:
            random.setstate(saved["rng"]["python"])
            np.random.set_state(saved["rng"]["numpy"])
            torch.set_rng_state(saved["rng"]["torch"].cpu())
            torch.cuda.set_rng_state_all([state.cpu() for state in saved["rng"]["cuda"]])
    elif latest.exists() or history.exists():
        raise RuntimeError("This variant already has training results; use --resume or move them aside")
    print(f"{variant}: {len(dataset)} train, {len(validation)} val; {sum(p.numel() for p in model.parameters())} parameters")
    for epoch in range(start_epoch, int(c["epochs"]) + 1):
        model.train()
        losses = []
        for restored, target, _ in train_loader:
            restored, target = restored.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp):
                corrected, _ = model(restored)
                loss = nn.functional.mse_loss(corrected, target)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), float(c["gradient_clip"]))
            scaler.step(optimizer); scaler.update()
            losses.append((float(loss.item()), restored.shape[0]))
        scheduler.step()
        score, rows = validate_proxy(model, val_loader, config["validation_scenes"], device)
        write_csv(log_dir / f"proxy_val_epoch_{epoch:03d}.csv", rows)
        mean_loss = sum(value * count for value, count in losses) / len(dataset)
        append_csv(history, {"epoch": epoch, "train_mse": mean_loss,
                             "val_scene_macro_psnr": score, "lr": optimizer.param_groups[0]["lr"]})
        improved = score > best_score + 1e-8
        if improved:
            best_score, patience_count = score, 0
        else:
            patience_count += 1
        state = {"variant": variant, "epoch": epoch, "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "scaler": scaler.state_dict(), "candidates": candidates,
                 "best_score": best_score, "patience_count": patience_count,
                 "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                         "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}}
        candidate = checkpoint_dir / f"proxy_top_epoch_{epoch:03d}.pth"
        if len(candidates) < int(c["top_k"]) or score > min(x["score"] for x in candidates):
            torch.save(state, candidate)
            candidates.append({"epoch": epoch, "score": score, "path": str(candidate)})
            candidates.sort(key=lambda x: x["score"], reverse=True)
            while len(candidates) > int(c["top_k"]):
                removed = candidates.pop()
                Path(removed["path"]).unlink(missing_ok=True)
        state["candidates"] = candidates
        torch.save(state, latest)
        save_json(candidates, checkpoint_dir / "top3_proxy.json")
        print(f"epoch {epoch:02d}: MSE {mean_loss:.8f}, scene macro PSNR {score:.4f}", flush=True)
        if patience_count >= int(c["early_stopping_patience"]):
            break


def predictor_tensor(image_u8: np.ndarray, size: tuple[int, int], device: torch.device) -> torch.Tensor:
    resized = Image.fromarray(image_u8).resize(size, Image.Resampling.LANCZOS)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    return torch.from_numpy(array.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)


@torch.inference_mode()
def infer_one(model: AblationModel, image_u8: np.ndarray, size: tuple[int, int],
              device: torch.device) -> tuple[np.ndarray, list[float]]:
    predictor = predictor_tensor(image_u8, size, device)
    parameters = model.predict_parameters(predictor)[0].float().cpu().numpy()
    return model.apply_numpy(image_u8, parameters), parameters.tolist()


def loaded_checkpoint(variant: str, config: dict, path: Path, device: torch.device):
    model = load_model(variant, config, device)
    saved = load_own_checkpoint(path, device)
    if saved["variant"] != variant:
        raise ValueError(f"Wrong variant in {path}")
    model.load_state_dict(saved["model"])
    model.eval()
    return model, saved


def select(config: dict, folder: Path, variant: str) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for checkpoint selection")
    device = torch.device("cuda")
    p, d = config["paths"], config["data"]
    left, right = Path(p["val_nafnet"]), Path(p["val_gt"])
    items = paired_names(left, right, int(d["val_count"]))
    size = tuple(d["val_predict_size"])
    checkpoint_dir = folder / "checkpoints"
    candidates = json.loads((checkpoint_dir / "top3_proxy.json").read_text(encoding="utf-8"))
    results = []
    for candidate in candidates:
        model, _ = loaded_checkpoint(variant, config, Path(candidate["path"]), device)
        rows = []
        for name in items:
            image, target = read_rgb(left / name), read_rgb(right / name)
            if image.shape != target.shape:
                raise ValueError(f"Shape mismatch: {name}")
            output, parameters = infer_one(model, image, size, device)
            rows.append({"image_name": name, "psnr": psnr(output, target),
                         "parameters": json.dumps(parameters)})
        score = macro(rows, config["validation_scenes"], ("psnr",))["psnr"]
        write_csv(folder / "results" / "fullres_validation" /
                  f"epoch_{candidate['epoch']:03d}.csv", rows)
        results.append({"epoch": candidate["epoch"], "scene_macro_psnr": score,
                        "checkpoint": candidate["path"]})
        print(f"epoch {candidate['epoch']}: full resolution scene macro PSNR {score:.4f}")
    results.sort(key=lambda x: x["scene_macro_psnr"], reverse=True)
    best = results[0]
    shutil.copy2(best["checkpoint"], checkpoint_dir / "best_fullres.pth")
    save_json({"candidates": results, "best": best},
              folder / "results" / "fullres_validation" / "summary.json")
    model, _ = loaded_checkpoint(variant, config, checkpoint_dir / "best_fullres.pth", device)
    restored_dir = folder / "results" / "fullres_validation" / "best" / "restored"
    restored_dir.mkdir(parents=True, exist_ok=True)
    for name in items:
        output, _ = infer_one(model, read_rgb(left / name), size, device)
        Image.fromarray(output).save(restored_dir / f"{Path(name).stem}.png")


def import_metrics(path: Path):
    spec = importlib.util.spec_from_file_location("shared_six_metrics", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test(config: dict, folder: Path, variant: str) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for LPIPS-Alex evaluation")
    device = torch.device("cuda")
    p, d = config["paths"], config["data"]
    left, right = Path(p["test_nafnet"]), Path(p["test_gt"])
    source_items = sorted(set(names(left)) & set(names(right)))
    items = selected_test_names(source_items, config)
    model, checkpoint = loaded_checkpoint(variant, config,
        folder / "checkpoints" / "best_fullres.pth", device)
    common = import_metrics(Path(p["six_metric_common"]))
    size = tuple(d["val_predict_size"])
    output_dir = folder / "results" / "test_5scenes"
    restored_dir = output_dir / "restored"
    restored_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, name in enumerate(items, 1):
        original, target = read_rgb(left / name), read_rgb(right / name)
        if original.shape != target.shape:
            raise ValueError(f"Shape mismatch: {name}")
        corrected, parameters = infer_one(model, original, size, device)
        corrected_path = restored_dir / f"{Path(name).stem}.png"
        Image.fromarray(corrected).save(corrected_path)
        restored = common.read_color_image(corrected_path)
        gt = common.read_color_image(right / name)
        rows.append({"image_name": name,
                     "psnr": common.calculate_psnr(restored, gt),
                     "ssim": common.calculate_ssim(restored, gt),
                     **{k:v for k,v in common.brightness(restored[...,::-1],gt[...,::-1]).items() if k in ("mae_y","wd_y")},
                     "ciede2000": common.calculate_ciede2000(restored, gt),
                     "parameters": json.dumps(parameters)})
        if index % 25 == 0 or index == len(items):
            print(f"test {index}/{len(items)}", flush=True)
    write_csv(output_dir / "per_image.csv", rows)
    metrics = ("psnr", "ssim", "ciede2000", "mae_y", "wd_y")
    per_scene = {}
    for label in config["test_scenes"]:
        group = [row for row in rows if scene(row["image_name"], config["test_scenes"]) == label]
        per_scene[label] = {"count": len(group), **{
            key: float(np.mean([row[key] for row in group])) for key in metrics}}
    summary = {"variant": variant, "checkpoint_epoch": checkpoint["epoch"],
               "image_count": len(items), "excluded_scenes": list(config["test_excluded_scenes"]),
               "image_mean": {key: float(np.mean([row[key] for row in rows])) for key in metrics},
               "scene_macro": macro(rows, config["test_scenes"], metrics),
               "per_scene": per_scene}
    save_json(summary, output_dir / "summary.json")
    excel_path = output_dir / "metrics_5scenes.xlsx"
    common.save_metrics_excel(rows, excel_path)
    workbook = load_workbook(excel_path)
    sheet = workbook.create_sheet("Scene_Macro", 0)
    sheet.append(["Variant", "Scene", "Count", "PSNR_dB", "SSIM", "CIEDE2000", "MAE-Y", "WD-Y"])
    for label, values in per_scene.items():
        sheet.append([variant, label, values["count"]] + [values[key] for key in metrics])
    sheet.append([variant, "Five-scene macro", len(items)] +
                 [summary["scene_macro"][key] for key in metrics])
    sheet.freeze_panes = "D2"
    for column in "ABCDEFGHI":
        sheet.column_dimensions[column].width = 18
    workbook.save(excel_path)
    workbook.close()
    print(f"Restored PNGs: {restored_dir}")
    print(f"Excel: {excel_path}")


def main(variant: str, folder: Path) -> None:
    parser = argparse.ArgumentParser(description=f"CGPCM ablation: {variant}")
    parser.add_argument("command", choices=("prepare", "train", "select", "test", "all"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--config", type=Path, default=folder.parent / "config.yml")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = folder.parent
    if args.command in {"prepare", "all"}:
        prepare(config, root)
    if args.command in {"train", "all"}:
        train(config, root, folder, variant, args.resume)
    if args.command in {"select", "all"}:
        select(config, folder, variant)
    if args.command in {"test", "all"}:
        test(config, folder, variant)
