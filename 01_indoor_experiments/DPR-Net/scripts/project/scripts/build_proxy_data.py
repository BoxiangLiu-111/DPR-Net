from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from photometric.dataset import list_images
from photometric.utils import load_config, save_json


def resized_copy(source: Path, destination: Path, size: tuple[int, int]) -> None:
    with Image.open(source) as image:
        rgb = image.convert("RGB")
        resized = rgb.resize(size, Image.Resampling.LANCZOS)
        destination.parent.mkdir(parents=True, exist_ok=True)
        resized.save(destination, compress_level=3)


def build_pair_set(
    source_n: Path,
    source_gt: Path,
    destination_n: Path,
    destination_gt: Path,
    size: tuple[int, int],
) -> list[str]:
    names = list_images(source_n)
    if names != list_images(source_gt):
        raise RuntimeError(f"Source names do not match: {source_n} and {source_gt}")
    for index, name in enumerate(names, 1):
        resized_copy(source_n / name, destination_n / name, size)
        resized_copy(source_gt / name, destination_gt / name, size)
        if index % 25 == 0 or index == len(names):
            print(f"  {index}/{len(names)}", flush=True)
    return names


def hash_names(names: list[str]) -> str:
    return hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=PROJECT / "configs" / "global_curve.yml"
    )
    parser.add_argument(
        "--rebuild", action="store_true", help="Delete and recreate only the proxy root"
    )
    args = parser.parse_args()
    config = load_config(args.config)
    p, d = config["paths"], config["data"]
    proxy_root = Path(p["proxy_root"])
    if args.rebuild and proxy_root.exists():
        resolved = proxy_root.resolve()
        project_resolved = PROJECT.resolve()
        if project_resolved not in resolved.parents:
            raise RuntimeError(f"Refusing to delete proxy path outside project: {resolved}")
        shutil.rmtree(resolved)

    print("Building train 512x384 proxies")
    train_names = build_pair_set(
        Path(p["train_nafnet"]),
        Path(p["train_gt"]),
        proxy_root / "train" / "nafnet",
        proxy_root / "train" / "gt",
        (int(d["train_width"]), int(d["train_height"])),
    )
    print("Building validation predictor 512x384 inputs")
    val_names = list_images(Path(p["val_nafnet"]))
    if val_names != list_images(Path(p["val_gt"])):
        raise RuntimeError("Validation NAFNet/GT names do not match")
    for index, name in enumerate(val_names, 1):
        resized_copy(
            Path(p["val_nafnet"]) / name,
            proxy_root / "val" / "predict_nafnet" / name,
            (int(d["val_predict_width"]), int(d["val_predict_height"])),
        )
        if index % 25 == 0 or index == len(val_names):
            print(f"  {index}/{len(val_names)}", flush=True)
    print("Building validation 960x720 evaluation pairs")
    build_pair_set(
        Path(p["val_nafnet"]),
        Path(p["val_gt"]),
        proxy_root / "val" / "eval_nafnet",
        proxy_root / "val" / "eval_gt",
        (int(d["val_proxy_width"]), int(d["val_proxy_height"])),
    )
    manifest = {
        "train_count": len(train_names),
        "val_count": len(val_names),
        "train_size": [int(d["train_width"]), int(d["train_height"])],
        "val_predict_size": [int(d["val_predict_width"]), int(d["val_predict_height"])],
        "val_eval_size": [int(d["val_proxy_width"]), int(d["val_proxy_height"])],
        "train_name_sha256": hash_names(train_names),
        "val_name_sha256": hash_names(val_names),
        "resize": "PIL.Image.Resampling.LANCZOS",
    }
    save_json(manifest, proxy_root / "manifest.json")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"PASS: proxy data written to {proxy_root}")


if __name__ == "__main__":
    main()

