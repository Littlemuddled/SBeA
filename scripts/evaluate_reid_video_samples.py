#!/usr/bin/env python3
"""Evaluate identity crop variants by aggregating probabilities over video samples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from efficientnet_pytorch import EfficientNet
from PIL import Image
from pycocotools import mask as mask_util
from torchvision import transforms as T


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--segmentation-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def fixed_square(center_x: float, center_y: float, side: int, width: int, height: int) -> list[int]:
    x1 = min(max(0, int(round(center_x - side / 2))), max(0, width - side))
    y1 = min(max(0, int(round(center_y - side / 2))), max(0, height - side))
    return [x1, y1, min(width, x1 + side), min(height, y1 + side)]


def clahe_bgr(image: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    channels = list(cv2.split(ycrcb))
    channels[0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(channels[0])
    return cv2.cvtColor(cv2.merge(channels), cv2.COLOR_YCrCb2BGR)


def variants(frame: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    height, width = frame.shape[:2]
    ys, xs = np.nonzero(mask)
    tight = [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)]
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    core_y, core_x = np.nonzero(distance >= min(10.0, float(distance.max()) * 0.3))
    center_x = (float(core_x.min()) + float(core_x.max())) / 2
    center_y = (float(core_y.min()) + float(core_y.max())) / 2
    specs = [("whole_tight", tight)]
    specs.extend((f"body_square_{side}", fixed_square(center_x, center_y, side, width, height)) for side in (96, 128, 160, 192, 224, 256))
    result = {}
    for name, (x1, y1, x2, y2) in specs:
        raw = frame[y1:y2, x1:x2]
        masked = np.where(mask[y1:y2, x1:x2, None], raw, 0)
        result[f"{name}_unmasked"] = raw
        result[f"{name}_unmasked_clahe"] = clahe_bgr(raw)
        result[f"{name}_masked_black"] = masked
        result[f"{name}_masked_black_clahe"] = clahe_bgr(masked)
    return result


def main() -> int:
    args = parse_args()
    state = torch.load(args.checkpoint, map_location="cpu")
    num_classes = int(state["_fc.weight"].shape[0])
    class_names = sorted([f"A{index}" for index in range(1, num_classes + 1)])
    model = EfficientNet.from_name("efficientnet-b4", num_classes=num_classes)
    load_result = model.load_state_dict(state, strict=True)
    device = torch.device(args.device)
    model.to(device).eval()
    preprocess = T.Compose(
        [T.Resize((380, 380)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    )

    payload = json.loads(args.segmentation_json.read_text(encoding="utf-8"))
    segmentations = payload["annotations"][0]["segmentations"]
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open {args.video}")
    video_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    usable_frames = min(video_frames, len(segmentations))
    frame_indices = np.linspace(0, usable_frames - 1, args.samples, dtype=int)
    tensors = []
    records = []
    for frame_index in frame_indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"Cannot read frame {frame_index}")
        frame_masks = [
            mask_util.decode(rle).astype(bool)
            for rle in segmentations[int(frame_index)]
            if rle is not None
        ]
        frame_masks = [mask for mask in frame_masks if mask.any()]
        if not frame_masks:
            raise RuntimeError(f"All instance masks are empty at frame {frame_index}")
        mask = max(frame_masks, key=np.count_nonzero)
        for variant_name, crop in variants(frame, mask).items():
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            tensors.append(preprocess(Image.fromarray(rgb)))
            records.append((int(frame_index), variant_name))
    capture.release()

    outputs = []
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for start in range(0, len(tensors), args.batch_size):
            batch = torch.stack(tensors[start : start + args.batch_size]).to(device)
            outputs.append(model(batch).softmax(dim=1).cpu().numpy())
    probabilities = np.concatenate(outputs)
    if not np.isfinite(probabilities).all():
        raise RuntimeError("Non-finite identity probabilities")

    variant_names = sorted({variant for _, variant in records})
    aggregate = []
    for variant_name in variant_names:
        indices = [index for index, (_, variant) in enumerate(records) if variant == variant_name]
        values = probabilities[indices]
        mean_probability = values.mean(axis=0)
        votes = np.bincount(values.argmax(axis=1), minlength=num_classes)
        order = np.argsort(mean_probability)[::-1]
        aggregate.append(
            {
                "variant": variant_name,
                "predicted_class_by_mean": int(order[0]),
                "predicted_id_by_mean": class_names[int(order[0])],
                "mean_confidence": float(mean_probability[order[0]]),
                "top3_mean": [
                    {"class": int(index), "id": class_names[int(index)], "probability": float(mean_probability[index])}
                    for index in order[:3]
                ],
                "majority_class": int(votes.argmax()),
                "majority_id": class_names[int(votes.argmax())],
                "votes": votes.tolist(),
            }
        )
    summary = {
        "video": str(args.video),
        "segmentation_json": str(args.segmentation_json),
        "checkpoint": str(args.checkpoint),
        "load_result": str(load_result),
        "class_names": class_names,
        "frames": frame_indices.tolist(),
        "samples": len(frame_indices),
        "variants": len(variant_names),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device),
        "aggregate": aggregate,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
