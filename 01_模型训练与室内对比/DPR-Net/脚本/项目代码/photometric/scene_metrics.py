from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np


def normalize_scene_ranges(raw_ranges: dict) -> OrderedDict[str, tuple[int, int]]:
    if not raw_ranges:
        raise ValueError("scene_ranges must not be empty")
    ranges: OrderedDict[str, tuple[int, int]] = OrderedDict()
    for scene, bounds in raw_ranges.items():
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ValueError(f"Invalid range for {scene}: {bounds}")
        start, end = int(bounds[0]), int(bounds[1])
        if start > end:
            raise ValueError(f"Invalid descending range for {scene}: {bounds}")
        ranges[str(scene)] = (start, end)
    return ranges


def scene_for_image(image_name: str, scene_ranges: dict[str, tuple[int, int]]) -> str:
    stem = Path(image_name).stem
    try:
        image_id = int(stem)
    except ValueError as error:
        raise ValueError(f"Image name must have a numeric stem: {image_name}") from error
    matches = [
        scene for scene, (start, end) in scene_ranges.items()
        if start <= image_id <= end
    ]
    if len(matches) != 1:
        raise ValueError(
            f"{image_name} must belong to exactly one scene, matched {matches}"
        )
    return matches[0]


def add_scene_labels(rows: list[dict], raw_ranges: dict) -> dict[str, tuple[int, int]]:
    scene_ranges = normalize_scene_ranges(raw_ranges)
    counts = {scene: 0 for scene in scene_ranges}
    for row in rows:
        name = row.get("image", row.get("image_name"))
        if name is None:
            raise KeyError("Each metric row needs image or image_name")
        scene = scene_for_image(str(name), scene_ranges)
        row["scene"] = scene
        counts[scene] += 1
    empty = [scene for scene, count in counts.items() if count == 0]
    if empty:
        raise ValueError(f"Configured scenes contain no images: {empty}")
    return scene_ranges


def summarize_by_scene(
    rows: list[dict], raw_ranges: dict, metric_keys: tuple[str, ...]
) -> tuple[dict[str, dict], dict[str, float]]:
    scene_ranges = add_scene_labels(rows, raw_ranges)
    per_scene: dict[str, dict] = {}
    for scene in scene_ranges:
        selected = [row for row in rows if row["scene"] == scene]
        per_scene[scene] = {"count": len(selected)}
        for key in metric_keys:
            per_scene[scene][key] = float(np.mean([float(row[key]) for row in selected]))
    macro = {
        key: float(np.mean([per_scene[scene][key] for scene in scene_ranges]))
        for key in metric_keys
    }
    return per_scene, macro
