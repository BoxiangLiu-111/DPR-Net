"""Test the new-dataset NAFNet checkpoint with the unified evaluation protocol.

The metric definitions, image quantization, full-resolution inference rules,
and Excel format are inherited unchanged from ``test_common_10scenes.py``.
Only the dataset path, expected pair count, model name, and checkpoint differ.
"""

from pathlib import Path
import sys

import numpy as np
import torch


MODEL_ROOT = Path("/root/autodl-tmp/Nafnet")
WEIGHTS_PATH = (
    MODEL_ROOT
    / "experiments/NAFNet-water-air-width32-ft-e500-bs16"
    / "models/net_g_9600.pth"
)
DATASET_ROOT = Path("/root/autodl-tmp/water - air/test")
EXPECTED_PAIR_COUNT = 301

# Make the uploaded NAFNet project and this script's common module importable.
sys.path.insert(0, str(MODEL_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from basicsr.models.archs.NAFNet_arch import NAFNet
import test_common_10scenes as common


# Reuse the previous common test standard without editing the common file.
common.DATASET_ROOT = DATASET_ROOT
common.INPUT_DIR = DATASET_ROOT / "input"
common.GT_DIR = DATASET_ROOT / "target"
common.EXPECTED_PAIR_COUNT = EXPECTED_PAIR_COUNT


NETWORK_OPTIONS = dict(
    img_channel=3,
    width=32,
    enc_blk_nums=[2, 2, 4, 8],
    middle_blk_num=12,
    dec_blk_nums=[2, 2, 2, 2],
)


def build_model(device: torch.device):
    try:
        checkpoint = torch.load(
            str(WEIGHTS_PATH), map_location="cpu", weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(str(WEIGHTS_PATH), map_location="cpu")

    state_dict, key = common.extract_state_dict(checkpoint)
    model = NAFNet(**NETWORK_OPTIONS)
    model.load_state_dict(common.strip_prefixes(state_dict), strict=True)
    print(f"Loaded checkpoint key: {key}")
    return model.eval().to(device)


def infer_image(
    model: torch.nn.Module,
    image_bgr: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    tensor = common.bgr_to_rgb_tensor(image_bgr).unsqueeze(0)
    tensor, height, width = common.pad_tensor_reflect(tensor, 16)
    tensor = tensor.to(device, non_blocking=True)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        prediction = model(tensor)
        if isinstance(prediction, (list, tuple)):
            prediction = prediction[-1]

    return common.tensor_to_bgr_uint8(
        prediction[0, :, :height, :width]
    )


if __name__ == "__main__":
    common.run_evaluation(
        model_name="NAFNet_newdatasets_net_g_9600",
        weights_path=WEIGHTS_PATH,
        build_model=build_model,
        infer_image=infer_image,
        inference_description=(
            "NAFNet width32 net_g_9600; direct CUDA AMP FP16; FP32 weights"
        ),
    )
