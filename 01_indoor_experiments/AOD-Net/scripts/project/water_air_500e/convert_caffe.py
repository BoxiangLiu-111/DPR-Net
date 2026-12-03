"""Convert the original author's five-convolution Caffe checkpoint to PyTorch.

Protobuf schema: BVLC/caffe src/caffe/proto/caffe.proto. The generated
caffe_pb2.py and original caffemodel are stored in ../pretrained.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pretrained"))
sys.path.insert(0, str(ROOT))
import caffe_pb2  # noqa: E402
from model import AODnet  # noqa: E402


def main() -> None:
    source = ROOT / "pretrained/AOD_Net.caffemodel"
    target = ROOT / "pretrained/AOD_Net_original_caffe_converted.pth"
    net = caffe_pb2.NetParameter()
    net.ParseFromString(source.read_bytes())
    layers = {layer.name: layer for layer in net.layer}
    state = {}
    for index in range(1, 6):
        layer = layers[f"conv{index}"]
        assert layer.type == "Convolution" and len(layer.blobs) == 2
        for name, blob in zip(("weight", "bias"), layer.blobs):
            shape = tuple(blob.shape.dim)
            state[f"conv{index}.{name}"] = torch.from_numpy(
                np.asarray(blob.data, dtype=np.float32).reshape(shape).copy()
            )
    model = AODnet()
    model.load_state_dict(state, strict=True)
    with torch.no_grad():
        output = model(torch.rand(1, 3, 32, 32))
    assert output.shape == (1, 3, 32, 32) and torch.isfinite(output).all()
    torch.save(state, target)
    record = {
        "source": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "converted": str(target),
        "converted_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "strict_load": True,
        "parameters": sum(p.numel() for p in model.parameters()),
        "mapping": "Caffe conv1..conv5 blobs 0/1 to PyTorch weight/bias",
    }
    (ROOT / "pretrained/conversion_record.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
