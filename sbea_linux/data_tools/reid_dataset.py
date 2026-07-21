"""从公开单鼠多视角视频构建无会话泄漏的 ReID 数据集。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from sbea_linux.reid import create_multiview_crop, load_segmentations


VIDEO_PATTERN = re.compile(
    r"^(?P<record>rec\d+)-(?P<animal>A\d+)-(?P<date>\d+)-camera-(?P<camera>\d+)\.avi$"
)


def discover_records(root: Path) -> dict[str, dict[str, Any]]:
    """发现一个官方单鼠目录，并严格检查四个相机及配套掩码。"""
    records: dict[str, dict[str, Any]] = {}
    for video in sorted(root.glob("*-camera-*.avi")):
        match = VIDEO_PATTERN.match(video.name)
        if match is None:
            raise RuntimeError(f"Unexpected identity video name: {video}")
        key = f"{match['record']}-{match['animal']}-{match['date']}"
        camera = int(match["camera"])
        item = records.setdefault(
            key,
            {
                "record": match["record"],
                "animal_id": match["animal"],
                "date": match["date"],
                "videos": {},
                "segmentations": {},
            },
        )
        segmentation = video.with_name(video.stem + "-correctedresult.json")
        if not segmentation.is_file():
            raise RuntimeError(f"Missing corrected segmentation: {segmentation}")
        item["videos"][camera] = video
        item["segmentations"][camera] = segmentation
    if not records:
        raise RuntimeError(f"No public identity records found in {root}")
    animals = [value["animal_id"] for value in records.values()]
    if len(set(animals)) != len(animals):
        raise RuntimeError(f"Duplicate animal records in {root}: {animals}")
    for key, item in records.items():
        cameras = sorted(item["videos"])
        if cameras != [0, 1, 2, 3] or sorted(item["segmentations"]) != cameras:
            raise RuntimeError(f"Record {key} cameras are {cameras}, expected 0..3")
    return records


def _valid_existing_crop(path: Path, image_size: int) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return image is not None and image.shape[:2] == (image_size, image_size)


def build_split(
    *,
    source_root: Path,
    output_root: Path,
    split: str,
    image_size: int,
    frame_stride: int,
) -> dict[str, Any]:
    """顺序处理一个会话 split；已有且可解码的 JPG 可安全断点续跑。"""
    records = discover_records(source_root)
    summaries: list[dict[str, Any]] = []
    for record_key, item in sorted(records.items()):
        cameras = sorted(item["videos"])
        masks = [load_segmentations(item["segmentations"][camera]) for camera in cameras]
        captures = [cv2.VideoCapture(str(item["videos"][camera])) for camera in cameras]
        if not all(capture.isOpened() for capture in captures):
            raise RuntimeError(f"Cannot open all cameras for {record_key}")
        video_counts = [int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) for capture in captures]
        frame_count = min(*video_counts, *(len(value) for value in masks))
        if frame_count < 1:
            raise RuntimeError(f"No synchronized frames for {record_key}")
        written = skipped = 0
        sample_path: Path | None = None
        for frame_index in range(frame_count):
            decoded = [capture.read() for capture in captures]
            if not all(ok for ok, _ in decoded):
                raise RuntimeError(f"Cannot read {record_key} frame {frame_index}")
            if frame_index % frame_stride:
                continue
            target = (
                output_root
                / split
                / item["animal_id"]
                / f"{record_key}_{frame_index:06d}.jpg"
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            if _valid_existing_crop(target, image_size):
                skipped += 1
                sample_path = sample_path or target
                continue
            crop = create_multiview_crop(
                [frame for _, frame in decoded],
                [value[frame_index] for value in masks],
                (image_size, image_size),
            )
            temporary = target.with_name(target.stem + ".part.jpg")
            if not cv2.imwrite(str(temporary), crop):
                raise RuntimeError(f"Cannot write temporary crop: {temporary}")
            temporary.replace(target)
            written += 1
            sample_path = sample_path or target
            if (written + skipped) % 100 == 0:
                print(
                    f"split={split} record={record_key} "
                    f"processed={written + skipped}",
                    flush=True,
                )
        for capture in captures:
            capture.release()
        summaries.append(
            {
                "record": record_key,
                "animal_id": item["animal_id"],
                "camera_count": len(cameras),
                "source_frame_count": frame_count,
                "selected_frame_count": (frame_count + frame_stride - 1) // frame_stride,
                "written_count": written,
                "resumed_count": skipped,
                "sample_path": str(sample_path) if sample_path else None,
            }
        )
    return {
        "source_root": str(source_root),
        "split": split,
        "record_count": len(summaries),
        "animal_ids": sorted(value["animal_id"] for value in summaries),
        "image_count": sum(value["selected_frame_count"] for value in summaries),
        "records": summaries,
    }


def _write_montage(output_root: Path, summaries: list[dict[str, Any]]) -> Path:
    """为每个 split/身份选一张图，输出人可直接检查的训练样本拼图。"""
    tiles: list[np.ndarray] = []
    for split_summary in summaries:
        for record in split_summary["records"]:
            image = cv2.imread(record["sample_path"], cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"Cannot decode montage sample: {record['sample_path']}")
            tile = image.copy()
            cv2.rectangle(tile, (0, 0), (tile.shape[1], 28), (0, 0, 0), -1)
            cv2.putText(
                tile,
                f"{split_summary['split']} {record['animal_id']}",
                (6, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            tiles.append(tile)
    columns = 5
    rows = []
    blank = np.zeros_like(tiles[0])
    for start in range(0, len(tiles), columns):
        row = tiles[start : start + columns]
        row += [blank] * (columns - len(row))
        rows.append(np.concatenate(row, axis=1))
    montage = np.concatenate(rows, axis=0)
    output = output_root / "visualizations" / "reid_train_validation_montage.jpg"
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), montage):
        raise RuntimeError(f"Cannot write ReID montage: {output}")
    return output


def build_public_reid_dataset(
    *,
    train_root: Path,
    validation_root: Path,
    output_root: Path,
    image_size: int = 224,
    frame_stride: int = 1,
) -> dict[str, Any]:
    """用不同会话分别构建 train/val，禁止同一原视频跨 split。"""
    if image_size < 32 or frame_stride < 1:
        raise ValueError("image_size must be >=32 and frame_stride positive")
    train = build_split(
        source_root=train_root,
        output_root=output_root,
        split="train",
        image_size=image_size,
        frame_stride=frame_stride,
    )
    validation = build_split(
        source_root=validation_root,
        output_root=output_root,
        split="val",
        image_size=image_size,
        frame_stride=frame_stride,
    )
    if train["animal_ids"] != validation["animal_ids"]:
        raise RuntimeError(
            f"Train/validation identities differ: {train['animal_ids']} vs "
            f"{validation['animal_ids']}"
        )
    montage = _write_montage(output_root, [train, validation])
    summary = {
        "success": True,
        "output_root": str(output_root),
        "image_size": image_size,
        "frame_stride": frame_stride,
        "split_policy": "train and validation are distinct published sessions",
        "train": train,
        "validation": validation,
        "visualization": str(montage),
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def build_public_reid_domain_dataset(
    *,
    source_root: Path,
    output_root: Path,
    domain_name: str,
    image_size: int = 224,
    frame_stride: int = 1,
) -> dict[str, Any]:
    """只重建一个公开场地/会话域，供同会话时间切分协议使用。

    与``build_public_reid_dataset``不同，这里不会把另一个场地伪装成validation；
    完整900帧先写入``train/ID``，再由``reid_temporal``按帧边界生成manifest。
    """

    if not str(domain_name).strip():
        raise ValueError("ReID domain_name must be non-empty")
    if image_size < 32 or frame_stride < 1:
        raise ValueError("image_size must be >=32 and frame_stride positive")
    result = build_split(
        source_root=source_root.resolve(),
        output_root=output_root.resolve(),
        split="train",
        image_size=image_size,
        frame_stride=frame_stride,
    )
    montage = _write_montage(output_root.resolve(), [result])
    summary = {
        "success": True,
        "output_root": str(output_root.resolve()),
        "domain_name": str(domain_name),
        "source_root": str(source_root.resolve()),
        "image_size": image_size,
        "frame_stride": frame_stride,
        "split_policy": (
            "single published domain reconstructed in full; temporal split is a separate step"
        ),
        "domain": result,
        "visualization": str(montage),
        "output_files": [str(montage)],
    }
    (output_root.resolve() / "domain_dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
