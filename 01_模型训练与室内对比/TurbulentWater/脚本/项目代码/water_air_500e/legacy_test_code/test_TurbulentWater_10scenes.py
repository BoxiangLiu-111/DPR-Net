"""Direct full-resolution test of TurbulentWater on the 10-scene dataset."""

from pathlib import Path
from types import SimpleNamespace
import os
import sys

import numpy as np
import torch


MODEL_ROOT = Path(os.environ.get('WATER_AIR_MODEL_ROOT', '/root/autodl-tmp/TurbulentWater'))
WEIGHTS_PATH = (
    MODEL_ROOT
    / "experiments/TurbulentWater_underwater_500epochs_noearlystop"
    / "models/best_psnr.pth"
)
sys.path.insert(0, str(MODEL_ROOT))

import networks
from test_common_10scenes import (
    bgr_to_rgb_tensor,
    extract_state_dict,
    pad_tensor_reflect,
    run_evaluation,
    strip_prefixes,
    tensor_to_bgr_uint8,
)


def build_model(device: torch.device):
    # Loss-only VGG/discriminator modules are omitted during inference.
    args = SimpleNamespace(
        weight_X_L1=1.0,
        weight_Y_L1=1.0,
        weight_Z_L1=1.0,
        weight_Y_VGG=0.0,
        weight_Z_VGG=0.0,
        weight_Z_Adv=0.0,
        freeze_cc_net=False,
        freeze_warp_net=False,
        warp_net=True,
        color_net=True,
        warp_net_downsample=3,
        color_net_downsample=3,
        color_net_skip=True,
        dim=32,
        n_res=8,
        norm="gn",
        denormalize=False,
    )
    model = networks.Model(args)
    try:
        checkpoint = torch.load(
            str(WEIGHTS_PATH), map_location="cpu", weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(str(WEIGHTS_PATH), map_location="cpu")
    state_dict, key = extract_state_dict(checkpoint)
    incompatible = model.load_state_dict(
        strip_prefixes(state_dict), strict=False
    )
    critical_missing = [
        name
        for name in incompatible.missing_keys
        if name.startswith(("cc_net.", "warp_net.", "color_net."))
    ]
    if critical_missing:
        raise RuntimeError(
            "TurbulentWater inference weights are missing: "
            f"{critical_missing[:10]}"
        )
    print(
        f"Loaded checkpoint key: {key}; ignored training-only keys: "
        f"{len(incompatible.unexpected_keys)}"
    )
    return model.eval().to(device)


def infer_image(model, image_bgr: np.ndarray, device: torch.device) -> np.ndarray:
    tensor = bgr_to_rgb_tensor(image_bgr).mul_(2.0).sub_(1.0).unsqueeze(0)
    tensor, height, width = pad_tensor_reflect(tensor, 8)
    tensor = tensor.to(device, non_blocking=True)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        _, _, _, prediction = model(tensor, cc=False)
        prediction = prediction.mul(0.5).add(0.5)
    return tensor_to_bgr_uint8(prediction[0, :, :height, :width])


if __name__ == "__main__":
    run_evaluation(
        model_name="TurbulentWater",
        weights_path=WEIGHTS_PATH,
        build_model=build_model,
        infer_image=infer_image,
        inference_description=(
            "validation-best full warp+color generators; direct CUDA AMP FP16"
        ),
    )
