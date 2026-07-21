"""公开 SBeA/VisTR 的 YTVIS 标注转换工具。

转换只重写轻量 JSON，不复制 3 万多张 JPG。YOLACT++ 因而可以直接读取
同一份公开图像，同时保留 train/valid/test 的官方划分，避免数据泄漏。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pycocotools import mask as mask_util


def _checked_rle(rle: dict[str, Any], *, context: str) -> dict[str, Any]:
    """规范化 RLE，并验证它能被 pycocotools 解码。"""
    if not isinstance(rle, dict) or set(rle) < {"size", "counts"}:
        raise RuntimeError(f"{context} has an invalid RLE")
    counts = rle["counts"]
    encoded = {
        "size": [int(value) for value in rle["size"]],
        "counts": counts.encode("ascii") if isinstance(counts, str) else counts,
    }
    if len(encoded["size"]) != 2 or float(mask_util.area(encoded)) <= 0:
        raise RuntimeError(f"{context} has an empty or malformed RLE")
    return {
        "size": encoded["size"],
        "counts": (
            counts
            if isinstance(counts, str)
            else bytes(counts).decode("ascii")
        ),
    }


def convert_split(
    *,
    annotation_path: Path,
    image_root: Path,
    output_path: Path,
    verify_images: bool = True,
) -> dict[str, Any]:
    """把一个 YTVIS split 展开为逐帧 COCO instance 标注。"""
    payload = json.loads(annotation_path.read_text(encoding="utf-8"))
    videos = payload.get("videos")
    tracks = payload.get("annotations")
    categories = payload.get("categories")
    if not isinstance(videos, list) or not videos:
        raise RuntimeError(f"No videos in {annotation_path}")
    if not isinstance(tracks, list) or not isinstance(categories, list):
        raise RuntimeError(f"Malformed YTVIS annotation: {annotation_path}")

    tracks_by_video: dict[int, list[dict[str, Any]]] = {}
    for track in tracks:
        tracks_by_video.setdefault(int(track["video_id"]), []).append(track)

    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    image_id = 1
    annotation_id = 1
    missing_images: list[str] = []
    empty_track_frames = 0
    for video in videos:
        video_id = int(video["id"])
        names = video.get("file_names")
        if not isinstance(names, list) or not names:
            raise RuntimeError(f"Video {video_id} has no file_names")
        width, height = int(video["width"]), int(video["height"])
        video_tracks = tracks_by_video.get(video_id, [])
        for frame_index, file_name in enumerate(names):
            image_path = image_root / str(file_name)
            if verify_images and not image_path.is_file():
                missing_images.append(str(image_path))
                if len(missing_images) >= 10:
                    raise RuntimeError(
                        "Missing referenced YTVIS images, first entries: "
                        + ", ".join(missing_images)
                    )
            images.append(
                {
                    "id": image_id,
                    "file_name": str(file_name),
                    "width": width,
                    "height": height,
                    "video_id": video_id,
                    "frame_index": frame_index,
                }
            )
            for track in video_tracks:
                segmentations = track.get("segmentations", [])
                if frame_index >= len(segmentations) or segmentations[frame_index] is None:
                    empty_track_frames += 1
                    continue
                context = f"video={video_id},frame={frame_index},track={track.get('id')}"
                rle = _checked_rle(segmentations[frame_index], context=context)
                encoded = {**rle, "counts": rle["counts"].encode("ascii")}
                bboxes = track.get("bboxes", [])
                areas = track.get("areas", [])
                bbox = bboxes[frame_index] if frame_index < len(bboxes) else None
                area = areas[frame_index] if frame_index < len(areas) else None
                if bbox is None:
                    bbox = mask_util.toBbox(encoded).astype(float).tolist()
                if area is None:
                    area = float(mask_util.area(encoded))
                bbox = [float(value) for value in bbox]
                area = float(area)
                if len(bbox) != 4 or bbox[2] <= 0 or bbox[3] <= 0 or area <= 0:
                    raise RuntimeError(f"{context} has invalid bbox/area")
                annotations.append(
                    {
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": int(track["category_id"]),
                        "segmentation": rle,
                        "bbox": bbox,
                        "area": area,
                        "iscrowd": int(track.get("iscrowd", 0)),
                        "source_track_id": int(track["id"]),
                    }
                )
                annotation_id += 1
            image_id += 1

    result = {"images": images, "annotations": annotations, "categories": categories}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    temporary.replace(output_path)
    return {
        "source_annotation": str(annotation_path),
        "image_root": str(image_root),
        "output_annotation": str(output_path),
        "video_count": len(videos),
        "image_count": len(images),
        "annotation_count": len(annotations),
        "empty_track_frames": empty_track_frames,
        "verified_images": verify_images,
    }


def convert_dataset(dataset_root: Path, output_root: Path) -> dict[str, Any]:
    """转换公开数据的三个官方 split，并写出可审计摘要。"""
    split_source_names = {
        "train": "instances_train_sub.json",
        "valid": "instances_valid_sub.json",
        "test": "instances_test_sub.json",
    }
    summaries = {}
    for split, source_name in split_source_names.items():
        summaries[split] = convert_split(
            annotation_path=dataset_root / "annotations" / source_name,
            image_root=dataset_root / split / "JPEGImages",
            output_path=output_root / f"instances_{split}.json",
        )
    visualization = _write_dataset_montage(
        annotation_path=output_root / "instances_train.json",
        image_root=dataset_root / "train" / "JPEGImages",
        output_path=output_root / "visualizations" / "yolact_dataset_montage.jpg",
    )
    summary = {
        "success": True,
        "dataset_root": str(dataset_root),
        "output_root": str(output_root),
        "splits": summaries,
        "zero_copy_images": True,
        "visualization": str(visualization),
    }
    summary_path = output_root / "conversion_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def _write_dataset_montage(
    *, annotation_path: Path, image_root: Path, output_path: Path
) -> Path:
    """把若干公开训练掩码叠加到原图，避免只产出机器可读 JSON。"""
    payload = json.loads(annotation_path.read_text(encoding="utf-8"))
    images = payload["images"]
    annotations_by_image: dict[int, list[dict[str, Any]]] = {}
    for annotation in payload["annotations"]:
        annotations_by_image.setdefault(int(annotation["image_id"]), []).append(annotation)
    sample_indices = np.linspace(0, len(images) - 1, min(12, len(images)), dtype=int)
    tiles: list[np.ndarray] = []
    for sample_index in sample_indices:
        item = images[int(sample_index)]
        frame = cv2.imread(str(image_root / item["file_name"]), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError(f"Cannot decode montage image: {item['file_name']}")
        overlay = frame.copy()
        for annotation in annotations_by_image.get(int(item["id"]), []):
            rle = annotation["segmentation"]
            decoded = mask_util.decode(
                {**rle, "counts": rle["counts"].encode("ascii")}
            ).astype(bool)
            overlay[decoded] = (40, 220, 80)
        frame = cv2.addWeighted(frame, 0.55, overlay, 0.45, 0)
        target_width = 360
        target_height = max(1, int(round(frame.shape[0] * target_width / frame.shape[1])))
        frame = cv2.resize(frame, (target_width, target_height))
        cv2.rectangle(frame, (0, 0), (target_width, 28), (0, 0, 0), -1)
        cv2.putText(
            frame,
            f"train image {item['id']}",
            (6, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        tiles.append(frame)
    columns = 3
    blank = np.zeros_like(tiles[0])
    rows = []
    for start in range(0, len(tiles), columns):
        row = tiles[start : start + columns]
        row += [blank] * (columns - len(row))
        rows.append(np.concatenate(row, axis=1))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), np.concatenate(rows, axis=0)):
        raise RuntimeError(f"Cannot write YOLACT dataset montage: {output_path}")
    return output_path
