"""Paired water-air fine-tuning and fixed-scene evaluation for AOD-Net/AirNet.

Run from either model folder: python -u water_air_500e/comparison.py train --config ...
"""
from __future__ import annotations

import argparse
import os
import csv
import hashlib
import json
import math
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE / "legacy_test_code"))
import test_common_10scenes as metric  # noqa: E402
from evaluate_restored_240 import evaluate, selected_names  # noqa: E402

VAL_SCENES = {"S04": (155, 164), "S10": (395, 503),
              "S24": (1186, 1207), "S25": (1208, 1232)}


def read_bgr(path):
    return metric.read_color_image(Path(path))


def image_tensor(image):
    return metric.bgr_to_rgb_tensor(image)


def names_for(root):
    a = {p.name for p in (root / "input").glob("*.png")}
    b = {p.name for p in (root / "target").glob("*.png")}
    if not a or a != b:
        raise ValueError(f"Input/target names do not match: {root}")
    return sorted(a)


class Paired(Dataset):
    def __init__(self, root, patch, flip, two_views=False):
        self.root = Path(root)
        self.names = names_for(self.root)
        self.patch = patch
        self.flip = flip
        self.two_views = two_views

    def __len__(self):
        return len(self.names)

    def crop(self, x, y):
        h, w = x.shape[:2]
        if min(h, w) < self.patch:
            raise ValueError(f"Image smaller than patch {self.patch}: {h}x{w}")
        top = random.randint(0, h - self.patch)
        left = random.randint(0, w - self.patch)
        x = x[top:top+self.patch, left:left+self.patch]
        y = y[top:top+self.patch, left:left+self.patch]
        if self.flip and random.random() < 0.5:
            x, y = cv2.flip(x, 1), cv2.flip(y, 1)
        return image_tensor(x), image_tensor(y)

    def __getitem__(self, index):
        name = self.names[index]
        x = read_bgr(self.root / "input" / name)
        y = read_bgr(self.root / "target" / name)
        if x.shape != y.shape:
            raise ValueError(name)
        a, target = self.crop(x, y)
        if self.two_views:
            b, _ = self.crop(x, y)  # second independent view of SAME source image
            return a, b, target
        return a, target


def load_model(config):
    name = config["model"]
    if name == "AOD-Net":
        from model import AODnet
        model = AODnet()
    elif name == "AirNet":
        from net.model import AirNet
        # AirNet's pretrained queue is K=256. This option controls queue size,
        # not the physical DataLoader batch used during fine-tuning.
        model = AirNet(SimpleNamespace(batch_size=config["model_queue_batch_size"]))
    else:
        raise ValueError(name)
    return model


def state(checkpoint):
    if isinstance(checkpoint, dict):
        if "model" in checkpoint:
            return checkpoint["model"]
        if "state_dict" in checkpoint:
            return checkpoint["state_dict"]
        if "net" in checkpoint:
            return checkpoint["net"]
    return checkpoint


def load_file(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # PyTorch 1.x used by the original AirNet release
        return torch.load(path, map_location=map_location)


def load_pretrained(model, path):
    raw = load_file(path)
    model.load_state_dict(state(raw), strict=True)
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def operator_backend(c):
    if c["model"] == "AirNet":
        from net.deform_conv import DCN_BACKEND
        return DCN_BACKEND
    return "standard_conv2d"


def runtime_info(c):
    model = load_model(c)
    return {"model": c["model"],
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "torch": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "operator_backend": operator_backend(c),
            "config": c}


def patch_airnet_queue(model):
    """Circular FIFO update that handles the 2-image final batch of 766/4.

    Identical to official MoCo for a full batch; it only fixes wraparound for
    a smaller last batch so every training pair is used each epoch.
    """
    moco = model.E.E

    @torch.no_grad()
    def enqueue(keys):
        n = keys.shape[0]
        ptr = int(moco.queue_ptr)
        first = min(n, moco.K - ptr)
        moco.queue[:, ptr:ptr+first] = keys[:first].T
        if n > first:
            moco.queue[:, :n-first] = keys[first:].T
        moco.queue_ptr[0] = (ptr+n) % moco.K

    moco._dequeue_and_enqueue = enqueue


def validate_config(c):
    assert c["epochs"] == 500 and c["seed"] == 42
    assert c["data"]["expected_train"] == 766
    assert c["data"]["expected_val"] == 166
    assert c["data"]["expected_test"] == 240
    assert c["selection_metric"] == "scene_macro_psnr"
    root = Path(c["data"]["root"])
    if not root.is_dir():
        raise FileNotFoundError(root)
    train, val = names_for(root / "train"), names_for(root / "val")
    test = names_for(root / "test")
    assert (len(train), len(val), len(test)) == (766, 166, 301)
    assert not (set(train)&set(val) or set(train)&set(test) or set(val)&set(test))
    assert len(selected_names(root)) == 240
    return root


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def positions(length, tile, stride):
    if length <= tile:
        return [0]
    values = list(range(0, length-tile+1, stride))
    if values[-1] != length-tile:
        values.append(length-tile)
    return values


@torch.inference_mode()
def infer_tiled(model, bgr, device, tile, overlap, amp):
    # Same overlap window and uint8 quantization as the Restormer test script.
    x = image_tensor(bgr).unsqueeze(0).to(device)
    h, w = x.shape[-2:]
    tile_h, tile_w = min(tile, h), min(tile, w)
    if tile_h != tile_w:
        raise ValueError("Expected image dimensions >= tile and square tiles")
    out = torch.zeros((1, 3, h, w), device=device, dtype=torch.float32)
    count = torch.zeros((1, 1, h, w), device=device, dtype=torch.float32)
    axis = torch.ones(tile, device=device)
    ramp = torch.linspace(1e-3, 1.0, overlap, device=device)
    axis[:overlap], axis[-overlap:] = ramp, ramp.flip(0)
    window = (axis[:, None] * axis[None, :])[None, None]
    context = torch.cuda.amp.autocast if device.type == "cuda" and amp else nullcontext
    for top in positions(h, tile, tile-overlap):
        for left in positions(w, tile, tile-overlap):
            patch = x[:, :, top:top+tile, left:left+tile]
            with context():
                pred = model(patch, patch) if hasattr(model, "E") else model(patch)
            out[:, :, top:top+tile, left:left+tile] += pred.float() * window
            count[:, :, top:top+tile, left:left+tile] += window
    return metric.tensor_to_bgr_uint8((out/count.clamp_min(1e-6))[0])


def scene(name):
    number = int(Path(name).stem)
    matches = [k for k, (a, b) in VAL_SCENES.items() if a <= number <= b]
    if len(matches) != 1:
        raise ValueError(f"Validation scene unclear: {name}")
    return matches[0]


@torch.inference_mode()
def validate(model, root, cfg, device):
    model.eval()
    rows = []
    for name in names_for(root / "val"):
        inp = read_bgr(root / "val/input" / name)
        gt = read_bgr(root / "val/target" / name)
        pred = infer_tiled(model, inp, device, cfg["inference"]["tile"],
                           cfg["inference"]["overlap"], cfg["inference"]["amp"])
        if pred.shape != gt.shape:
            raise ValueError(name)
        difference = (pred.astype(np.float32)-gt.astype(np.float32))/255.0
        val_loss = float(np.mean(difference**2)) if cfg["model"] == "AOD-Net" else float(np.mean(np.abs(difference)))
        rows.append((scene(name), metric.calculate_psnr(pred, gt),
                     metric.calculate_ssim(pred, gt), val_loss))
    per_scene = {s: float(np.mean([r[1] for r in rows if r[0] == s]))
                 for s in VAL_SCENES}
    return float(np.mean(list(per_scene.values()))), float(np.mean([r[2] for r in rows])), float(np.mean([r[3] for r in rows]))


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(d):
    random.setstate(d["python"]); np.random.set_state(d["numpy"])
    torch.set_rng_state(d["torch"])
    if torch.cuda.is_available() and d["cuda"] is not None:
        torch.cuda.set_rng_state_all(d["cuda"])


def save_checkpoint(path, model, optimizer, scheduler, epoch, step, best, c):
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "epoch": epoch, "step": step,
                "best_psnr": best, "rng": rng_state(), "config": c}, path)


def train(c):
    root = validate_config(c)
    if not torch.cuda.is_available():
        raise RuntimeError("Full training requires a CUDA server")
    seed_all(c["seed"])
    device = torch.device("cuda:0")
    model = load_model(c)
    pretrained = ROOT / c["pretrained"]
    sha = load_pretrained(model, pretrained)
    if c["model"] == "AirNet":
        patch_airnet_queue(model)
    model.to(device)
    print(f"Strict pretrained load OK: {pretrained} sha256={sha}", flush=True)
    info = runtime_info(c); info["pretrained_sha256"] = sha
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs/run_metadata.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Runtime: {info['gpu']} torch={info['torch']} backend={info['operator_backend']}", flush=True)
    ds = Paired(root / "train", c["patch_size"], c["augmentation"]["hflip"],
                c["model"] == "AirNet")
    loader = DataLoader(ds, batch_size=c["batch_size"], shuffle=True,
                        drop_last=False, num_workers=c["num_workers"], pin_memory=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=c["optimizer"]["lr"],
                                 weight_decay=c["optimizer"]["weight_decay"])
    if c["scheduler"]["type"] == "constant":
        lr_factor = lambda e: 1.0
    else:
        step_size = c["scheduler"]["step_epochs"]
        gamma = c["scheduler"]["gamma"]
        lr_factor = lambda e: gamma ** (e // step_size)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_factor)
    ckpt_dir = ROOT / "checkpoints"; ckpt_dir.mkdir(exist_ok=True)
    log_dir = ROOT / "logs"; log_dir.mkdir(exist_ok=True)
    stem = c["experiment_name"]
    best_path, last_path = ckpt_dir / f"{stem}_best.pth", ckpt_dir / f"{stem}_last.pth"
    start, step, best = 1, 0, -math.inf
    if last_path.exists() and c["resume"]:
        d = load_file(last_path)
        model.load_state_dict(d["model"], strict=True)
        optimizer.load_state_dict(d["optimizer"])
        scheduler.load_state_dict(d["scheduler"])
        start, step, best = d["epoch"]+1, d["step"], d["best_psnr"]
        restore_rng(d["rng"])
        print(f"Resumed after epoch {d['epoch']}", flush=True)
    history = ROOT / "results/training_history.csv"
    history.parent.mkdir(exist_ok=True)
    fields = ["epoch", "global_step", "train_loss", "l1_loss", "contrast_loss",
              "val_loss", "val_scene_macro_psnr", "val_ssim", "lr", "best_psnr",
              "epoch_seconds", "peak_gpu_mib"]
    writer_tb = SummaryWriter(str(log_dir / "tensorboard"))
    with history.open("a", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if file.tell() == 0: writer.writeheader()
        for epoch in range(start, c["epochs"]+1):
            model.train(); begin = time.monotonic(); totals=[]; l1s=[]; ces=[]
            torch.cuda.reset_peak_memory_stats(device)
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                if c["model"] == "AirNet":
                    x1, x2, y = [z.to(device, non_blocking=True) for z in batch]
                    pred, logits, labels = model(x1, x2)
                    l1 = F.l1_loss(pred, y)
                    ce = F.cross_entropy(logits, labels)
                    loss = l1 + c["loss"]["contrast_weight"] * ce
                    l1s.append(l1.item()); ces.append(ce.item())
                else:
                    x, y = [z.to(device, non_blocking=True) for z in batch]
                    pred = model(x)
                    loss = F.mse_loss(pred, y)
                    l1s.append(loss.item())
                if not torch.isfinite(loss): raise FloatingPointError("Nonfinite train loss")
                loss.backward(); optimizer.step(); step += 1; totals.append(loss.item())
                if step % c["log_every_steps"] == 0:
                    print(f"epoch={epoch}/500 step={step} loss={loss.item():.6f}", flush=True)
            val_psnr = val_ssim = val_loss = None
            if epoch % c["validation_every_epochs"] == 0 or epoch == c["epochs"]:
                val_psnr, val_ssim, val_loss = validate(model, root, c, device)
                if val_psnr > best:
                    best = val_psnr
                    save_checkpoint(best_path, model, optimizer, scheduler,
                                    epoch, step, best, c)
                writer_tb.add_scalar("val/scene_macro_psnr", val_psnr, epoch)
            elapsed = time.monotonic()-begin
            row = dict(epoch=epoch, global_step=step, train_loss=np.mean(totals),
                       l1_loss=np.mean(l1s), contrast_loss=np.mean(ces) if ces else "",
                       val_loss=val_loss if val_loss is not None else "",
                       val_scene_macro_psnr=val_psnr if val_psnr is not None else "",
                       val_ssim=val_ssim if val_ssim is not None else "",
                       lr=optimizer.param_groups[0]["lr"], best_psnr=best,
                       epoch_seconds=elapsed,
                       peak_gpu_mib=torch.cuda.max_memory_allocated(device)/2**20)
            writer.writerow(row); file.flush()
            writer_tb.add_scalar("train/total_loss", row["train_loss"], epoch)
            if ces: writer_tb.add_scalar("train/contrast_loss", row["contrast_loss"], epoch)
            print(f"epoch={epoch}/500 mean_loss={row['train_loss']:.6f} "
                  f"val_macro_psnr={val_psnr} best={best:.4f} "
                  f"seconds={elapsed:.1f} peakMiB={row['peak_gpu_mib']:.0f}", flush=True)
            scheduler.step()
            save_checkpoint(last_path, model, optimizer, scheduler, epoch, step, best, c)
    writer_tb.close()
    plot_curves(history, ROOT / "results")


def plot_curves(history, output):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with history.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for key, name in [("train_loss", "loss_curve.png"),
                      ("val_scene_macro_psnr", "validation_psnr_curve.png")]:
        x = [int(r["epoch"]) for r in rows if r[key]]
        y = [float(r[key]) for r in rows if r[key]]
        plt.figure(figsize=(7, 4)); plt.plot(x, y); plt.xlabel("Epoch")
        plt.ylabel(key); plt.grid(alpha=.3); plt.tight_layout()
        plt.savefig(output / name, dpi=180); plt.close()


def export_excel(metric_dir, c, checkpoint, output_dir=None):
    from openpyxl import Workbook
    summary = json.loads((metric_dir / "summary.json").read_text(encoding="utf-8"))
    with (metric_dir / "per_image.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    result = Path(output_dir) if output_dir is not None else ROOT / "results"
    result.mkdir(parents=True, exist_ok=True)
    def save(name, header, records):
        wb = Workbook(); ws = wb.active; ws.append(header)
        for record in records: ws.append(record)
        wb.save(result / name)
    cols = ["psnr", "ssim", "lpips", "ciede2000", "ambe_gt", "mae_y"]
    save("metrics_per_image.xlsx", ["image_name", "scene", *cols],
         [[r["image_name"], r["scene"], *[float(r[k]) for k in cols]] for r in rows])
    save("metrics_per_scene.xlsx", ["scene", *cols],
         [[s, *[summary["per_scene"][s][k] for k in cols]] for s in summary["included_scenes"]])
    save("metrics_summary.xlsx", ["model", "checkpoint", "pretrained", "source_commit",
                                  "aggregation", "test_images", "tile", "overlap", "amp", *cols],
         [[c["model"], str(checkpoint), c["pretrained"], c["source_commit"],
           "scene_macro", 240, c["inference"]["tile"], c["inference"]["overlap"],
           c["inference"]["amp"],
           *[summary["scene_macro"][k] for k in cols]]])


def test(c):
    root = validate_config(c)
    device = torch.device(c["inference"]["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Configured CUDA device is unavailable")
    checkpoint = ROOT / "checkpoints" / (c["experiment_name"]+"_best.pth")
    if not checkpoint.is_file(): raise FileNotFoundError(checkpoint)
    model = load_model(c).to(device)
    model.load_state_dict(state(load_file(checkpoint, map_location=device)), strict=True)
    model.eval()
    output = ROOT / "results/restored_images"; output.mkdir(parents=True, exist_ok=True)
    names = selected_names(root)
    for index, name in enumerate(names, 1):
        inp = read_bgr(root / "test/input" / name)
        pred = infer_tiled(model, inp, device, c["inference"]["tile"],
                           c["inference"]["overlap"], c["inference"]["amp"])
        assert pred.shape == inp.shape
        metric.write_color_image(output / name, pred)
        print(f"[{index}/240] {name} restored", flush=True)
    assert {p.name for p in output.glob("*.png")} == set(names)
    metric_dir = ROOT / "results/metrics"
    evaluate(root, output, metric_dir, HERE / "legacy_test_code/test_common_10scenes.py")
    export_excel(metric_dir, c, checkpoint)
    report = {"model": c["model"], "checkpoint": str(checkpoint),
              "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              "runtime": runtime_info(c), "config": c,
              "metrics": json.loads((metric_dir / "summary.json").read_text(encoding="utf-8"))}
    (ROOT / "results/experiment_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    scores = report["metrics"]["scene_macro"]
    lines = [f"# {c['model']} formal comparison test", "",
             f"- Selected checkpoint: `{checkpoint}`",
             f"- Checkpoint SHA256: `{report['checkpoint_sha256']}`",
             f"- Test images: 240 in five scenes; aggregation: scene macro mean",
             f"- GPU: {report['runtime']['gpu']}",
             f"- PyTorch: {report['runtime']['torch']}",
             f"- Operator backend: {report['runtime']['operator_backend']}",
             f"- Inference tile/overlap: {c['inference']['tile']}/{c['inference']['overlap']}",
             f"- Inference AMP: {c['inference']['amp']}", "",
             "| Metric | Scene macro |", "|---|---:|"]
    lines += [f"| {key.upper()} | {scores[key]:.4f} |" for key in
              ("psnr", "ssim", "lpips", "ciede2000", "ambe_gt", "mae_y")]
    (ROOT / "results/experiment_report.md").write_text(
        "\n".join(lines)+"\n", encoding="utf-8")
    print("Formal test complete: 240 images, scene-macro metrics in results/metrics/summary.json")


def smoke(c):
    root = validate_config(c); seed_all(c["seed"])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = load_model(c)
    sha = load_pretrained(model, ROOT / c["pretrained"])
    if c["model"] == "AirNet": patch_airnet_queue(model)
    model.to(device).train()
    ds = Paired(root / "train", c["patch_size"], True, c["model"] == "AirNet")
    batch = next(iter(DataLoader(ds, batch_size=c.get("smoke_batch_size", c["batch_size"]),
                                 num_workers=0)))
    opt = torch.optim.Adam(model.parameters(), lr=c["optimizer"]["lr"])
    if c["model"] == "AirNet":
        x1, x2, y = [z.to(device) for z in batch]
        pred, logits, labels = model(x1, x2)
        loss = F.l1_loss(pred, y) + c["loss"]["contrast_weight"]*F.cross_entropy(logits, labels)
    else:
        x, y = [z.to(device) for z in batch]; pred = model(x); loss = F.mse_loss(pred, y)
    loss.backward(); opt.step(); assert torch.isfinite(loss)
    model.eval()
    name = names_for(root / "val")[0]
    inp = read_bgr(root / "val/input" / name)
    # Small patch smoke; full 4K tiled validation is a cloud preflight gate.
    patch = inp[:c["patch_size"], :c["patch_size"]]
    out = infer_tiled(model, patch, device, c["patch_size"],
                      min(32, c["patch_size"]//4), False)
    assert out.shape == patch.shape
    if c.get("smoke_full_image", False):
        full = infer_tiled(model, inp, device, c["inference"]["tile"],
                           c["inference"]["overlap"], c["inference"]["amp"])
        assert full.shape == inp.shape
        full_psnr = metric.calculate_psnr(
            full, read_bgr(root / "val/target" / name))
        print(f"Full-image validation smoke: {name}, PSNR={full_psnr:.4f}", flush=True)
    tmp = ROOT / "checkpoints/smoke_tmp.pth"; tmp.parent.mkdir(exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict()}, tmp)
    check = load_model(c); check.load_state_dict(load_file(tmp)["model"], strict=True)
    tmp.unlink()
    print(json.dumps({"smoke": "passed", "model": c["model"],
                      "pretrained_sha256": sha, "loss": float(loss),
                      "output_shape": out.shape, "device": str(device),
                      "backend": operator_backend(c)}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["smoke", "train", "test"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path,
                        help="Override the dataset root for this action")
    parser.add_argument("--smoke-batch-size", type=int,
                        help="Local resource override; full cloud smoke uses configured batch")
    parser.add_argument("--full-image-smoke", action="store_true",
                        help="Also test actual full-resolution tiled validation inference")
    args = parser.parse_args()
    c = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.dataset_root is not None:
        c["data"]["root"] = str(args.dataset_root)
    elif args.action == "test" and os.name == "nt":
        c["data"]["root"] = "D:/water - air"
    if args.smoke_batch_size is not None:
        c["smoke_batch_size"] = args.smoke_batch_size
    if args.full_image_smoke:
        c["smoke_full_image"] = True
    {"smoke": smoke, "train": train, "test": test}[args.action](c)


if __name__ == "__main__": main()
