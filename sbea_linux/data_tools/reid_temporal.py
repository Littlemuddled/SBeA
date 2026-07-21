"""从公开30秒单鼠crop构建无帧重叠的80/20时间切分ReID协议。"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np


IMAGE_PATTERN = re.compile(
    r"^(?P<record>rec\d+)-(?P<animal>A\d+)-(?P<date>\d+)_(?P<frame>\d+)\.(?:jpg|jpeg|png)$",
    re.IGNORECASE,
)


def parse_reid_image(path: Path) -> dict[str, Any]:
    match = IMAGE_PATTERN.match(path.name)
    if match is None:
        raise RuntimeError(f"无法解析ReID帧号: {path}")
    if path.parent.name != match["animal"]:
        raise RuntimeError(f"ReID目录身份与文件身份不一致: {path}")
    return {
        "path": path.resolve(),
        "record": match["record"],
        "animal": match["animal"],
        "date": match["date"],
        "frame": int(match["frame"]),
    }


def discover_temporal_records(source_root: Path) -> dict[str, list[dict[str, Any]]]:
    if not source_root.is_dir():
        raise RuntimeError(f"ReID时间切分源目录不存在: {source_root}")
    result = {}
    for class_root in sorted(path for path in source_root.iterdir() if path.is_dir()):
        images = sorted(
            [
                path for path in class_root.iterdir()
                if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
            ],
            key=lambda path: parse_reid_image(path)["frame"],
        )
        if not images:
            raise RuntimeError(f"ReID身份目录为空: {class_root}")
        records = [parse_reid_image(path) for path in images]
        frames = [record["frame"] for record in records]
        expected = list(range(frames[0], frames[0] + len(frames)))
        if frames != expected:
            raise RuntimeError(f"ReID帧不连续或重复: {class_root}")
        sessions = {(record["record"], record["animal"], record["date"]) for record in records}
        if len(sessions) != 1:
            raise RuntimeError(f"一个身份目录混入多个会话: {class_root}")
        result[class_root.name] = records
    if len(result) < 2:
        raise RuntimeError("ReID时间协议至少需要两个身份")
    counts = {len(records) for records in result.values()}
    starts = {records[0]["frame"] for records in result.values()}
    if len(counts) != 1 or len(starts) != 1:
        raise RuntimeError("各身份必须有相同、对齐的连续帧数")
    return result


def _montage(
    selected: list[tuple[Path, str]], output: Path, cell_width: int = 224
) -> Path:
    tiles = []
    for path, label in selected:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"无法解码ReID边界样本: {path}")
        tile = cv2.resize(image, (cell_width, cell_width))
        cv2.rectangle(tile, (0, 0), (cell_width, 28), (0, 0, 0), -1)
        cv2.putText(tile, label, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    columns = 5
    blank = np.zeros_like(tiles[0])
    rows = []
    for start in range(0, len(tiles), columns):
        row = tiles[start : start + columns]
        row += [blank] * (columns - len(row))
        rows.append(np.concatenate(row, axis=1))
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), np.concatenate(rows, axis=0)):
        raise RuntimeError(f"无法写ReID时间边界拼图: {output}")
    return output


def build_temporal_reid_manifest(
    *,
    source_root: Path,
    output_dir: Path,
    training_fraction: float = 0.8,
    fps: float = 30.0,
) -> dict[str, Any]:
    """按每个公开短视频的前80%/后20%切分，不复制大图、不跨帧泄漏。"""

    if not 0 < training_fraction < 1 or fps <= 0:
        raise ValueError("training_fraction必须在(0,1)，fps必须为正")
    records = discover_temporal_records(source_root.resolve())
    rows = []
    boundaries = {}
    selected_visuals = []
    for animal, items in sorted(records.items()):
        boundary = int(math.floor(len(items) * training_fraction))
        if not 1 <= boundary < len(items):
            raise RuntimeError(f"ReID时间切分产生空split: {animal}")
        train_items, val_items = items[:boundary], items[boundary:]
        if {item["path"] for item in train_items} & {item["path"] for item in val_items}:
            raise RuntimeError(f"ReID时间切分路径重叠: {animal}")
        rows.extend((str(item["path"]), animal, "train") for item in train_items)
        rows.extend((str(item["path"]), animal, "val") for item in val_items)
        boundaries[animal] = {
            "record": train_items[0]["record"],
            "date": train_items[0]["date"],
            "source_frame_count": len(items),
            "train_frame_start": train_items[0]["frame"],
            "train_frame_stop_exclusive": val_items[0]["frame"],
            "validation_frame_start": val_items[0]["frame"],
            "validation_frame_stop_exclusive": val_items[-1]["frame"] + 1,
            "train_count": len(train_items),
            "validation_count": len(val_items),
        }
        selected_visuals.extend([
            (train_items[-1]["path"], f"{animal} train last"),
            (val_items[0]["path"], f"{animal} val first"),
        ])
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "label", "split"])
        writer.writerows(rows)
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    montage = _montage(
        selected_visuals, output_dir / "visualizations" / "temporal_split_boundary.jpg"
    )
    frame_count = len(next(iter(records.values())))
    boundary = int(math.floor(frame_count * training_fraction))
    summary = {
        "success": True,
        "source_root": str(source_root.resolve()),
        "protocol": "same published session, first 80% train / last 20% validation",
        "paper_protocol_comparability": (
            "ratio matches the paper's first-4min/last-1min split, but the published "
            "clips contain only 900 frames (30 seconds), so duration is not equivalent"
        ),
        "paper_duration_exact": False,
        "fps": fps,
        "source_duration_seconds": frame_count / fps,
        "train_duration_seconds": boundary / fps,
        "validation_duration_seconds": (frame_count - boundary) / fps,
        "training_fraction": training_fraction,
        "identity_count": len(records),
        "identities": sorted(records),
        "train_image_count": sum(value["train_count"] for value in boundaries.values()),
        "validation_image_count": sum(
            value["validation_count"] for value in boundaries.values()
        ),
        "path_overlap_count": 0,
        "boundaries": boundaries,
        "manifest": str(manifest),
        "manifest_sha256": digest,
        "visualization": str(montage),
        "output_files": [str(manifest), str(montage)],
    }
    (output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def build_external_reid_manifest(
    *,
    source_root: Path,
    output_dir: Path,
    split: str = "test",
) -> dict[str, Any]:
    """把一个完整独立场地写成外部评价manifest，不参与训练或选模。"""

    if split != "test":
        raise ValueError("独立ReID外部域必须显式写为test，不能伪装成train/val")
    records = discover_temporal_records(source_root.resolve())
    rows: list[tuple[str, str, str]] = []
    selected_visuals: list[tuple[Path, str]] = []
    boundaries: dict[str, dict[str, Any]] = {}
    for animal, items in sorted(records.items()):
        rows.extend((str(item["path"]), animal, split) for item in items)
        selected_visuals.extend(
            [
                (items[0]["path"], f"{animal} test first"),
                (items[len(items) // 2]["path"], f"{animal} test middle"),
                (items[-1]["path"], f"{animal} test last"),
            ]
        )
        boundaries[animal] = {
            "record": items[0]["record"],
            "date": items[0]["date"],
            "frame_start": items[0]["frame"],
            "frame_stop_exclusive": items[-1]["frame"] + 1,
            "count": len(items),
        }
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "label", "split"])
        writer.writerows(rows)
    if len({path for path, _label, _split in rows}) != len(rows):
        raise RuntimeError("ReID独立test manifest存在重复路径")
    montage = _montage(
        selected_visuals,
        output_dir / "visualizations" / "external_test_samples.jpg",
    )
    summary = {
        "success": True,
        "source_root": str(source_root.resolve()),
        "source_role": "independent_external_test",
        "split": split,
        "used_for_training": False,
        "used_for_epoch_selection": False,
        "identity_count": len(records),
        "identities": sorted(records),
        "image_count": len(rows),
        "path_overlap_count": 0,
        "boundaries": boundaries,
        "manifest": str(manifest),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "visualization": str(montage),
        "output_files": [str(manifest), str(montage)],
    }
    (output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
