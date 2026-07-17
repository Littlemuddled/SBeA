#!/usr/bin/env python3
"""Build a COCO instance dataset for the released SBeA YOLACT++ trainer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
from pycocotools import mask as mask_util

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.coca import decode_sbea_segmentations, encode_mask, read_video_frames


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--segmentation-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--mask-start-frame", type=int, default=0)
    parser.add_argument("--frame-count", type=int, required=True)
    parser.add_argument("--training-fraction", type=float, default=0.8)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.start_frame < 0 or args.mask_start_frame < 0 or args.frame_count < 2:
        raise ValueError("Invalid YOLACT dataset frame range")
    if not 0 < args.training_fraction < 1:
        raise ValueError("training-fraction must be in (0, 1)")
    frames = read_video_frames(args.video, args.start_frame, args.frame_count)
    masks = decode_sbea_segmentations(
        args.segmentation_json, args.mask_start_frame, args.frame_count
    )
    if masks.shape[0] != len(frames):
        raise RuntimeError("Frame and mask counts differ")
    image_root = args.output_dir / "images"
    annotation_root = args.output_dir / "annotations"
    image_root.mkdir(parents=True, exist_ok=True)
    annotation_root.mkdir(parents=True, exist_ok=True)
    images, annotations = [], []
    annotation_id = 1
    for index, (frame, packed_masks) in enumerate(zip(frames, masks)):
        height, width = frame.shape[:2]
        name = f"{index:012d}.jpg"
        if not cv2.imwrite(str(image_root / name), frame):
            raise RuntimeError(f"Cannot write YOLACT image: {name}")
        images.append({"id": index + 1, "file_name": name, "width": width, "height": height})
        for mask in packed_masks:
            rle = encode_mask(mask)
            encoded = {**rle, "counts": rle["counts"].encode("ascii")}
            area = float(mask_util.area(encoded))
            bbox = mask_util.toBbox(encoded).astype(float).tolist()
            if area <= 0 or bbox[2] <= 0 or bbox[3] <= 0:
                raise RuntimeError(f"Empty YOLACT annotation at frame {index}")
            annotations.append({
                "id": annotation_id, "image_id": index + 1, "category_id": 1,
                "segmentation": rle, "area": area, "bbox": bbox, "iscrowd": 0,
            })
            annotation_id += 1
    split = int(round(args.frame_count * args.training_fraction))
    split = max(1, min(args.frame_count - 1, split))
    outputs = {}
    for name, selected_images in (("train", images[:split]), ("valid", images[split:])):
        ids = {image["id"] for image in selected_images}
        dataset = {
            "images": selected_images,
            "annotations": [item for item in annotations if item["image_id"] in ids],
            # Category 1 intentionally uses the checkpoint's first foreground channel.
            "categories": [{"id": 1, "name": "mouse", "supercategory": "animal"}],
        }
        path = annotation_root / f"instances_{name}.json"
        path.write_text(json.dumps(dataset, separators=(",", ":")), encoding="utf-8")
        outputs[name] = str(path)
    summary = {
        "success": True, "video": str(args.video),
        "segmentation_json": str(args.segmentation_json),
        "labels_source": "model/pseudo masks; manually review before scientific training",
        "source_frame_start": args.start_frame, "mask_frame_start": args.mask_start_frame,
        "frame_count": args.frame_count, "animal_count": int(masks.shape[1]),
        "train_images": split, "valid_images": args.frame_count - split,
        "annotation_count": len(annotations), "image_root": str(image_root),
        "train_info": outputs["train"], "valid_info": outputs["valid"],
        "output_files": ["annotations/instances_train.json", "annotations/instances_valid.json"],
    }
    (args.output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
