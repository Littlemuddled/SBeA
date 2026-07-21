#!/usr/bin/env python3
"""把公开四相机rec11分割结果整理成可审计的VisTR/YTVIS训练集。

该脚本只复制真实视频帧并复用作者公开RLE监督，不生成空标注、不修改原始数据。
输出包含数据预览图、短视频和完整来源摘要，便于训练前人工检查。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pycocotools import mask as mask_util


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--segmentation-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--camera-count", type=int, default=4)
    parser.add_argument("--frame-count", type=int, default=900)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    return parser.parse_args()


def source_json(root: Path, camera: int) -> Path:
    matches = sorted((root / f"camera-{camera}").glob("*-correctedresult.json"))
    if len(matches) != 1:
        raise RuntimeError(f"camera-{camera} correctedresult数量必须为1: {matches}")
    return matches[0]


def decode_rle(rle: dict[str, Any], expected_size: tuple[int, int]) -> tuple[float, list[float]]:
    value = dict(rle)
    if isinstance(value.get("counts"), str):
        value["counts"] = value["counts"].encode("ascii")
    if tuple(value.get("size", ())) != expected_size:
        raise RuntimeError(f"RLE尺寸不匹配: {value.get('size')} != {expected_size}")
    area = float(mask_util.area(value))
    box = mask_util.toBbox(value).astype(float).tolist()
    if area <= 0 or box[2] <= 0 or box[3] <= 0:
        raise RuntimeError("发现空RLE标注")
    return area, box


def load_segmentations(path: Path, start: int, count: int) -> list[list[dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    packed = payload["annotations"][0]["segmentations"]
    selected = packed[start : start + count]
    if len(selected) != count or not selected:
        raise RuntimeError(f"分割帧数不足: {path}")
    instance_count = len(selected[0])
    if instance_count < 1 or any(len(frame) != instance_count for frame in selected):
        raise RuntimeError(f"实例数量变化: {path}")
    if any(rle is None for frame in selected for rle in frame):
        raise RuntimeError(f"发现None mask: {path}")
    return selected


def main() -> int:
    args = parse_args()
    if args.camera_count < 1 or args.frame_count < 9 or args.frame_count % 9:
        raise ValueError("camera-count必须为正，frame-count必须是不小于9的9倍数")
    if args.start_frame < 0 or not 1 <= args.jpeg_quality <= 100:
        raise ValueError("start-frame或jpeg-quality无效")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"拒绝覆盖非空输出目录: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    image_root = args.output_dir / "train" / "JPEGImages"
    annotation_root = args.output_dir / "annotations"
    image_root.mkdir(parents=True, exist_ok=True)
    annotation_root.mkdir(parents=True, exist_ok=True)
    videos: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    previews: list[np.ndarray] = []
    source_records: list[dict[str, Any]] = []
    instance_count: int | None = None
    common_shape: tuple[int, int] | None = None
    preview_video = cv2.VideoWriter(
        str(args.output_dir / "dataset_preview.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (640, 480),
    )
    if not preview_video.isOpened():
        raise RuntimeError("无法创建dataset_preview.mp4")

    for camera in range(args.camera_count):
        video_path = args.video_root / f"rec11-A1A2-20220803-camera-{camera}.avi"
        segmentation_path = source_json(args.segmentation_root, camera)
        segmentations = load_segmentations(segmentation_path, args.start_frame, args.frame_count)
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError(f"无法打开视频: {video_path}")
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if args.start_frame + args.frame_count > total:
            raise RuntimeError(f"视频帧数不足: {video_path} total={total}")
        capture.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)
        video_id = camera + 1
        file_names: list[str] = []
        height = width = None
        camera_frames: list[np.ndarray] = []
        for local_index in range(args.frame_count):
            ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError(f"读取视频失败: camera={camera} frame={local_index}")
            if height is None:
                height, width = frame.shape[:2]
                common_shape = common_shape or (height, width)
                if common_shape != (height, width):
                    raise RuntimeError("四路视频分辨率不一致")
            name = f"video_{video_id:04d}/{local_index:06d}.jpg"
            target = image_root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(target), frame, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality]):
                raise RuntimeError(f"写入视频帧失败: {target}")
            file_names.append(name)
            if local_index in np.linspace(0, args.frame_count - 1, 6, dtype=int):
                panel = frame.copy()
                for rle in segmentations[local_index]:
                    value = dict(rle)
                    value["counts"] = value["counts"].encode("ascii") if isinstance(value["counts"], str) else value["counts"]
                    mask = mask_util.decode(value).astype(bool)
                    panel[mask] = (0.55 * panel[mask] + 0.45 * np.array([0, 0, 255])).astype(np.uint8)
                previews.append(cv2.resize(panel, (640, 480), interpolation=cv2.INTER_AREA))
            if local_index % 30 == 0:
                panel = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)
                cv2.putText(panel, f"camera-{camera} frame={local_index}", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
                preview_video.write(panel)
            camera_frames.append(frame)
        capture.release()
        if instance_count is None:
            instance_count = len(segmentations[0])
        elif instance_count != len(segmentations[0]):
            raise RuntimeError("四路实例数不一致")
        camera_annotations: list[dict[str, Any]] = []
        for instance in range(instance_count):
            rles: list[dict[str, Any]] = []
            areas: list[float] = []
            boxes: list[list[float]] = []
            for frame_masks in segmentations:
                rle = dict(frame_masks[instance])
                area, box = decode_rle(rle, (height, width))
                rle["counts"] = rle["counts"].decode("ascii") if isinstance(rle["counts"], bytes) else rle["counts"]
                rles.append(rle)
                areas.append(area)
                boxes.append(box)
            camera_annotations.append({
                "id": camera * instance_count + instance + 1,
                "video_id": video_id,
                "category_id": 1,
                "segmentations": rles,
                "areas": areas,
                "bboxes": boxes,
                "iscrowd": 0,
            })
        videos.append({"id": video_id, "width": width, "height": height, "length": args.frame_count, "file_names": file_names})
        annotations.extend(camera_annotations)
        source_records.append({"camera": camera, "video": str(video_path), "segmentation_json": str(segmentation_path), "video_id": video_id, "frame_count": args.frame_count, "instance_count": instance_count})
    preview_video.release()
    if not previews:
        raise RuntimeError("没有生成预览帧")
    columns = 3
    rows = (len(previews) + columns - 1) // columns
    montage = np.zeros((rows * 480, columns * 640, 3), dtype=np.uint8)
    for index, image in enumerate(previews):
        row, column = divmod(index, columns)
        montage[row * 480 : (row + 1) * 480, column * 640 : (column + 1) * 640] = image
    if not cv2.imwrite(str(args.output_dir / "dataset_preview.jpg"), montage):
        raise RuntimeError("无法写入dataset_preview.jpg")
    dataset = {"videos": videos, "annotations": annotations, "categories": [{"id": 1, "name": "mouse", "supercategory": "animal"}]}
    annotation_path = annotation_root / "instances_train_sub.json"
    annotation_path.write_text(json.dumps(dataset, separators=(",", ":")), encoding="utf-8")
    summary = {"success": True, "camera_count": args.camera_count, "frame_count_per_camera": args.frame_count, "instance_count": instance_count, "height": common_shape[0], "width": common_shape[1], "videos": len(videos), "annotations": len(annotations), "annotation": str(annotation_path), "preview_image": str(args.output_dir / "dataset_preview.jpg"), "preview_video": str(args.output_dir / "dataset_preview.mp4"), "sources": source_records}
    (args.output_dir / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
