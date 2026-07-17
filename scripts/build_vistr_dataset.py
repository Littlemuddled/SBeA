#!/usr/bin/env python3
"""Convert a video plus tracked RLE masks into the VisTR YTVIS contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
from pycocotools import mask as mask_util


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--segmentation-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--frame-count", type=int, required=True)
    parser.add_argument("--video-id", type=int, default=1)
    parser.add_argument("--category-name", default="mouse")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.start_frame < 0 or args.frame_count < 1 or args.video_id < 1:
        raise ValueError("start-frame, frame-count, and video-id are invalid")
    payload = json.loads(args.segmentation_json.read_text(encoding="utf-8"))
    source_segmentations = payload["annotations"][0]["segmentations"]
    stop = args.start_frame + args.frame_count
    if len(source_segmentations) < stop:
        raise RuntimeError(
            f"Segmentation has {len(source_segmentations)} frames, requested through {stop}"
        )
    selected = source_segmentations[args.start_frame:stop]
    instance_count = len(selected[0])
    if instance_count < 1 or any(len(frame) != instance_count for frame in selected):
        raise RuntimeError("Segmentation instance count is empty or changes by frame")

    image_root = args.output_dir / "train" / "JPEGImages" / f"video_{args.video_id:04d}"
    annotation_root = args.output_dir / "annotations"
    image_root.mkdir(parents=True, exist_ok=True)
    annotation_root.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")
    video_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if stop > video_frames:
        raise RuntimeError(f"Video has {video_frames} frames, requested through {stop}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)
    file_names = []
    height = width = None
    for local_frame in range(args.frame_count):
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"Cannot read source frame {args.start_frame + local_frame}")
        if height is None:
            height, width = frame.shape[:2]
        elif frame.shape[:2] != (height, width):
            raise RuntimeError("Video frame dimensions change")
        name = f"video_{args.video_id:04d}/{local_frame:06d}.jpg"
        if not cv2.imwrite(str(args.output_dir / "train" / "JPEGImages" / name), frame):
            raise RuntimeError(f"Failed to write frame: {name}")
        file_names.append(name)
    capture.release()

    annotations = []
    for instance in range(instance_count):
        rles = []
        areas = []
        boxes = []
        for local_frame, frame_segmentations in enumerate(selected):
            rle = frame_segmentations[instance]
            if rle is None:
                raise RuntimeError(f"Null mask frame={local_frame}, instance={instance}")
            encoded = {"size": list(rle["size"]), "counts": rle["counts"]}
            if encoded["size"] != [height, width]:
                raise RuntimeError(
                    f"Mask dimensions {encoded['size']} != video {[height, width]}"
                )
            encoded_bytes = {**encoded, "counts": encoded["counts"].encode("ascii")}
            area = float(mask_util.area(encoded_bytes))
            box = mask_util.toBbox(encoded_bytes).astype(float).tolist()
            if area <= 0 or box[2] <= 0 or box[3] <= 0:
                raise RuntimeError(f"Empty mask frame={local_frame}, instance={instance}")
            rles.append(encoded)
            areas.append(area)
            boxes.append(box)
        annotations.append(
            {
                "id": instance + 1,
                "video_id": args.video_id,
                "category_id": 1,
                "segmentations": rles,
                "areas": areas,
                "bboxes": boxes,
                "iscrowd": 0,
            }
        )
    dataset = {
        "videos": [
            {
                "id": args.video_id,
                "width": width,
                "height": height,
                "length": args.frame_count,
                "file_names": file_names,
            }
        ],
        "annotations": annotations,
        "categories": [{"id": 1, "name": args.category_name, "supercategory": "animal"}],
    }
    annotation_path = annotation_root / "instances_train_sub.json"
    annotation_path.write_text(json.dumps(dataset, separators=(",", ":")), encoding="utf-8")
    summary = {
        "success": True,
        "video": str(args.video),
        "segmentation_json": str(args.segmentation_json),
        "source_frame_start": args.start_frame,
        "source_frame_stop": stop,
        "frame_count": args.frame_count,
        "instance_count": instance_count,
        "height": height,
        "width": width,
        "annotation": str(annotation_path),
        "image_root": str(args.output_dir / "train" / "JPEGImages"),
    }
    (args.output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
