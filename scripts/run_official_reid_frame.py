#!/usr/bin/env python3
"""Run the released EfficientNet-b4 identity model on real segmented crops."""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_util
from torchvision import transforms as T


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--segmentation-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--padding", type=float, default=0.2)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def register_release_namespaces(tracker_root: Path) -> None:
    train_root = tracker_root / "SocialBehaviorAtlas" / "train_utils"
    reid_root = train_root / "reid_models"
    # Do not put reid_root itself on sys.path: its Windows-only vendored
    # efficientnet_pytorch directory would shadow the portable site package.
    sys.path[:0] = [str(train_root), str(tracker_root)]
    paths = {
        "SocialBehaviorAtlas": tracker_root / "SocialBehaviorAtlas",
        "SocialBehaviorAtlas.train_utils": train_root,
        "SocialBehaviorAtlas.train_utils.reid_models": reid_root,
    }
    for name, path in paths.items():
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module


def read_frame(video: Path, frame_index: int) -> np.ndarray:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"Cannot read frame {frame_index}: {video}")
    return frame


def square_box(mask: np.ndarray, padding: float, width: int, height: int) -> list[int]:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise RuntimeError("Empty segmentation mask")
    center_x = (float(xs.min()) + float(xs.max())) / 2
    center_y = (float(ys.min()) + float(ys.max())) / 2
    side = int(np.ceil(max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1) * (1 + 2 * padding)))
    x1 = min(max(0, int(round(center_x - side / 2))), max(0, width - side))
    y1 = min(max(0, int(round(center_y - side / 2))), max(0, height - side))
    return [x1, y1, min(width, x1 + side), min(height, y1 + side)]


def fixed_square_box(center_x: float, center_y: float, side: int, width: int, height: int) -> list[int]:
    x1 = min(max(0, int(round(center_x - side / 2))), max(0, width - side))
    y1 = min(max(0, int(round(center_y - side / 2))), max(0, height - side))
    return [x1, y1, min(width, x1 + side), min(height, y1 + side)]


def clahe_bgr(image: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    channels = list(cv2.split(ycrcb))
    channels[0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(channels[0])
    return cv2.cvtColor(cv2.merge(channels), cv2.COLOR_YCrCb2BGR)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tracker_root = args.repo / "SBeA_tracker" / "SBeA-Windows-main"
    register_release_namespaces(tracker_root)
    # The release vendors model.py/utils.py only as Windows .pyd files. The
    # official environment also depends on the same upstream Python package;
    # using it preserves the architecture and allows strict weight loading.
    from efficientnet_pytorch import EfficientNet

    state_dict = torch.load(args.checkpoint, map_location="cpu")
    classifier_weight = state_dict["_fc.weight"]
    num_classes = int(classifier_weight.shape[0])
    model = EfficientNet.from_name("efficientnet-b4", num_classes=num_classes)
    load_result = model.load_state_dict(state_dict, strict=True)
    device = torch.device(args.device)
    model.to(device).eval()

    frame = read_frame(args.video, args.frame)
    height, width = frame.shape[:2]
    payload = json.loads(args.segmentation_json.read_text(encoding="utf-8"))
    rles = payload["annotations"][0]["segmentations"][args.frame]
    masks = [mask_util.decode(rle).astype(bool) for rle in rles]
    boxes = [square_box(mask, args.padding, width, height) for mask in masks]
    class_names = sorted([f"A{index}" for index in range(1, num_classes + 1)])
    preprocess = T.Compose(
        [
            T.Resize((380, 380)),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    inputs = []
    crop_records = []
    crop_panels = []
    for instance, (mask, padded_box) in enumerate(zip(masks, boxes)):
        ys, xs = np.nonzero(mask)
        tight_box = [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)]
        distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
        core_y, core_x = np.nonzero(distance >= min(10.0, float(distance.max()) * 0.3))
        center_x = (float(core_x.min()) + float(core_x.max())) / 2
        center_y = (float(core_y.min()) + float(core_y.max())) / 2
        crop_specs = [("whole_padded", padded_box), ("whole_tight", tight_box)]
        crop_specs.extend(
            (f"body_square_{side}", fixed_square_box(center_x, center_y, side, width, height))
            for side in (96, 128, 160, 192, 224, 256)
        )
        for crop_name, box in crop_specs:
            x1, y1, x2, y2 = box
            variants = {
                f"{crop_name}_unmasked": frame[y1:y2, x1:x2],
                f"{crop_name}_masked_black": np.where(mask[y1:y2, x1:x2, None], frame[y1:y2, x1:x2], 0),
            }
            variants.update({f"{name}_clahe": clahe_bgr(crop) for name, crop in list(variants.items())})
            for variant_name, crop_bgr in variants.items():
                crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                inputs.append(preprocess(Image.fromarray(crop_rgb)))
                crop_records.append({"instance": instance, "variant": variant_name, "crop_box_xyxy": box})
                panel = cv2.resize(crop_bgr, (380, 380), interpolation=cv2.INTER_LINEAR)
                crop_panels.append(panel)

    batch = torch.stack(inputs).to(device)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        logits = model(batch)
        probabilities = logits.softmax(dim=1)
    if not torch.isfinite(probabilities).all():
        raise RuntimeError("Non-finite EfficientNet identity probabilities")
    probabilities_np = probabilities.cpu().numpy()
    predictions = []
    for record, values in zip(crop_records, probabilities_np):
        order = np.argsort(values)[::-1]
        predictions.append(
            {
                **record,
                "predicted_class": int(order[0]),
                "predicted_id": class_names[int(order[0])],
                "confidence": float(values[order[0]]),
                "top3": [
                    {
                        "class": int(index),
                        "id": class_names[int(index)],
                        "probability": float(values[index]),
                    }
                    for index in order[:3]
                ],
                "probabilities": values.tolist(),
            }
        )

    for panel, prediction in zip(crop_panels, predictions):
        label = (
            f'inst {prediction["instance"]} {prediction["variant"]} '
            f'{prediction["predicted_id"]} class {prediction["predicted_class"]} p={prediction["confidence"]:.3f}'
        )
        cv2.putText(panel, label, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    montage = np.concatenate(crop_panels, axis=1)
    if not cv2.imwrite(str(args.output_dir / "reid_frame_crops.png"), montage):
        raise RuntimeError("Cannot write identity crop montage")
    summary = {
        "video": str(args.video),
        "segmentation_json": str(args.segmentation_json),
        "checkpoint": str(args.checkpoint),
        "frame": args.frame,
        "architecture": "efficientnet-b4",
        "num_classes": num_classes,
        "load_result": str(load_result),
        "preprocess": "Resize(380x380), ToTensor, ImageNet Normalize",
        "class_names": class_names,
        "class_to_id_mapping": "torchvision ImageFolder lexicographic ordering inferred from official A1..A10 recording names; class_indices.json is absent",
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device),
        "predictions": predictions,
    }
    (args.output_dir / "reid_frame_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    np.savez_compressed(args.output_dir / "reid_frame_probabilities.npz", probabilities=probabilities_np)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
