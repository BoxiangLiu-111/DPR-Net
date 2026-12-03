from __future__ import annotations
import math, csv, hashlib
from pathlib import Path
from typing import Any
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import lpips
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import structural_similarity
from openpyxl import Workbook
def read_color_image(path: Path) -> np.ndarray:
    encoded = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return image

def write_color_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise RuntimeError(f"Failed to encode image: {path}")
    encoded.tofile(str(path.with_suffix(".png")))

def bgr_to_rgb_tensor(image: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb.transpose(2, 0, 1)).float().div_(255.0)

def tensor_to_bgr_uint8(tensor: torch.Tensor) -> np.ndarray:
    rgb = (
        tensor.detach()
        .float()
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .byte()
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

def pad_tensor_reflect(tensor: torch.Tensor, multiple: int):
    height, width = tensor.shape[-2:]
    pad_h = (multiple - height % multiple) % multiple
    pad_w = (multiple - width % multiple) % multiple
    if pad_h or pad_w:
        tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode="reflect")
    return tensor, height, width

def extract_state_dict(checkpoint: Any):
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint is not a state-dict container.")
    for key in ("params_ema", "params", "state_dict", "model"):
        value = checkpoint.get(key)
        if isinstance(value, dict):
            return value, key
    if checkpoint and all(torch.is_tensor(value) for value in checkpoint.values()):
        return checkpoint, "checkpoint root"
    raise KeyError(
        "No params_ema, params, state_dict, model, or plain state dict found."
    )

def strip_prefixes(state_dict: dict, prefixes=("module.",)) -> dict:
    cleaned = {}
    for name, value in state_dict.items():
        new_name = name
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if new_name.startswith(prefix):
                    new_name = new_name[len(prefix):]
                    changed = True
                    break
        cleaned[new_name] = value
    return cleaned

def calculate_psnr(restored_bgr: np.ndarray, gt_bgr: np.ndarray) -> float:
    restored = cv2.cvtColor(restored_bgr, cv2.COLOR_BGR2RGB).astype(np.float64)
    gt = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB).astype(np.float64)
    mse = float(np.mean((restored - gt) ** 2))
    return (
        float("inf")
        if mse == 0.0
        else float(10.0 * math.log10(255.0**2 / mse))
    )

def calculate_ssim(restored_bgr: np.ndarray, gt_bgr: np.ndarray) -> float:
    restored = cv2.cvtColor(restored_bgr, cv2.COLOR_BGR2RGB)
    gt = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)
    return float(
        structural_similarity(
            restored,
            gt,
            data_range=255,
            channel_axis=2,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
            win_size=11,
            K1=0.01,
            K2=0.03,
        )
    )

def calculate_lpips(restored_bgr, gt_bgr, lpips_model, device) -> float:
    restored = (
        bgr_to_rgb_tensor(restored_bgr).mul_(2).sub_(1).unsqueeze(0).to(device)
    )
    gt = bgr_to_rgb_tensor(gt_bgr).mul_(2).sub_(1).unsqueeze(0).to(device)
    with torch.inference_mode():
        return float(lpips_model(restored, gt).item())

def calculate_ciede2000(restored_bgr: np.ndarray, gt_bgr: np.ndarray) -> float:
    restored = (
        cv2.cvtColor(restored_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    )
    gt = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return float(np.mean(deltaE_ciede2000(rgb2lab(restored), rgb2lab(gt))))

def validate_pair(output, target):
    if output.dtype != np.uint8 or target.dtype != np.uint8:
        raise ValueError('Require final quantized uint8 images, not floats or uint16')
    if output.shape != target.shape or output.ndim != 3 or output.shape[2] != 3:
        raise ValueError(f'Expected paired HxWx3 RGB images: {output.shape}, {target.shape}')

def brightness(output, target):
    """Exact uint8 luma support histogram; W1 uses no coarse histogram bins."""
    validate_pair(output,target)
    hist = np.zeros(255001, dtype=np.int64)
    signed = absolute = squared = 0
    for top in range(0,output.shape[0],64):
        a,b = output[top:top+64].astype(np.int32), target[top:top+64].astype(np.int32)
        ya = 299*a[...,0]+587*a[...,1]+114*a[...,2]
        yb = 299*b[...,0]+587*b[...,1]+114*b[...,2]
        d = (ya-yb).astype(np.int64)
        signed += int(d.sum()); absolute += int(np.abs(d).sum())
        squared += int((d*d).sum())
        hist += np.bincount(ya.ravel(),minlength=255001)-np.bincount(yb.ravel(),minlength=255001)
    n = output.shape[0]*output.shape[1]
    mse = squared/(n*255000.0**2)
    return {'ambe_gt': abs(signed)/(n*255000.0), 'mae_y': absolute/(n*255000.0),
            'wd_y': int(np.abs(np.cumsum(hist)).sum())/(n*255000.0)}

MAIN = ('psnr','ssim','lpips','ciede2000','ambe_gt','mae_y')
ABLATION = ('psnr','ssim','ciede2000','mae_y','wd_y')
METRICS = MAIN + ('wd_y',)

def score(restored, target, perceptual, device, metrics=MAIN):
    values={}
    for name in metrics:
        if name in ('ambe_gt','mae_y','wd_y'): continue
        fn=globals()['calculate_'+name]
        values[name]=fn(restored,target,perceptual,device) if name=='lpips' else fn(restored,target)
    if set(metrics)&{'ambe_gt','mae_y','wd_y'}:
        values.update(brightness(restored[...,::-1],target[...,::-1]))
    return {k:values[k] for k in metrics}

def save_metrics_excel(rows, output_path):
    p=Path(output_path);p.parent.mkdir(parents=True,exist_ok=True)
    wb=Workbook();ws=wb.active;ws.title='Per_Image'
    keys=[k for k in ('image_name',*METRICS) if rows and k in rows[0]]
    ws.append(keys)
    for row in rows: ws.append([row[k] for k in keys])
    wb.save(p)
