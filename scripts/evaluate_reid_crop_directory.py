#!/usr/bin/env python3
"""Evaluate released SBeA ReID weights on an official crop directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from efficientnet_pytorch import EfficientNet
from PIL import Image
from torchvision import transforms as T


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--crop-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-id")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    paths = sorted(args.crop_dir.rglob("*.jpg"))
    if not paths:
        raise RuntimeError(f"No JPG crops found below {args.crop_dir}")

    state = torch.load(args.checkpoint, map_location="cpu")
    if "state_dict" in state:
        state = state["state_dict"]
    num_classes = int(state["_fc.weight"].shape[0])
    # torchvision.datasets.ImageFolder uses lexical directory ordering.
    class_names = sorted(f"A{index}" for index in range(1, num_classes + 1))
    model = EfficientNet.from_name("efficientnet-b4", num_classes=num_classes)
    load_result = model.load_state_dict(state, strict=True)
    device = torch.device(args.device)
    model.to(device).eval()
    preprocess = T.Compose(
        [
            T.Resize((args.image_size, args.image_size)),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    tensors = [preprocess(Image.open(path).convert("RGB")) for path in paths]
    outputs = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for start in range(0, len(tensors), args.batch_size):
            batch = torch.stack(tensors[start : start + args.batch_size]).to(device)
            outputs.append(model(batch).softmax(dim=1).cpu().numpy())
    probabilities = np.concatenate(outputs)
    if probabilities.shape != (len(paths), num_classes) or not np.isfinite(probabilities).all():
        raise RuntimeError(f"Invalid probability array: {probabilities.shape}")

    predicted = probabilities.argmax(axis=1)
    mean_probability = probabilities.mean(axis=0)
    mean_order = np.argsort(mean_probability)[::-1]
    votes = np.bincount(predicted, minlength=num_classes)
    records = []
    for path, row, prediction in zip(paths, probabilities, predicted):
        order = np.argsort(row)[::-1]
        records.append(
            {
                "path": str(path),
                "predicted_class": int(prediction),
                "predicted_id": class_names[int(prediction)],
                "confidence": float(row[prediction]),
                "top3": [
                    {"class": int(i), "id": class_names[int(i)], "probability": float(row[i])}
                    for i in order[:3]
                ],
            }
        )
    summary = {
        "crop_dir": str(args.crop_dir),
        "checkpoint": str(args.checkpoint),
        "load_result": str(load_result),
        "image_size": args.image_size,
        "crop_count": len(paths),
        "class_names": class_names,
        "aggregate": {
            "predicted_class_by_mean": int(mean_order[0]),
            "predicted_id_by_mean": class_names[int(mean_order[0])],
            "mean_confidence": float(mean_probability[mean_order[0]]),
            "top3_mean": [
                {"class": int(i), "id": class_names[int(i)], "probability": float(mean_probability[i])}
                for i in mean_order[:3]
            ],
            "majority_class": int(votes.argmax()),
            "majority_id": class_names[int(votes.argmax())],
            "votes": votes.tolist(),
        },
        "expected_id": args.expected_id,
        "frame_accuracy": (
            float(np.mean([class_names[int(i)] == args.expected_id for i in predicted]))
            if args.expected_id is not None
            else None
        ),
        "aggregate_correct": (
            class_names[int(mean_order[0])] == args.expected_id if args.expected_id is not None else None
        ),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "records"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
