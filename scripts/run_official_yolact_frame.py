#!/usr/bin/env python3
"""Run the released YOLACT++ checkpoint and Linux DCNv2 on a real frame."""

from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
import torch
from pycocotools import mask as mask_util

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.inference.yolact_checkpoint import load_yolact_state_dict
from scipy.optimize import linear_sum_assignment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--reference-json", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def register_release_namespaces(tracker_root: Path, yolact_root: Path) -> None:
    dcn_root = yolact_root / "external" / "DCNv2"
    sys.path[:0] = [str(dcn_root), str(yolact_root), str(tracker_root)]
    namespace_paths = {
        "SocialBehaviorAtlas": tracker_root / "SocialBehaviorAtlas",
        "SocialBehaviorAtlas.train_utils": tracker_root / "SocialBehaviorAtlas" / "train_utils",
        "SocialBehaviorAtlas.train_utils.yolact": yolact_root,
    }
    for module_name, module_path in namespace_paths.items():
        module = types.ModuleType(module_name)
        module.__path__ = [str(module_path)]
        sys.modules[module_name] = module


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


def compare_reference(reference_path: Path, frame_index: int, masks: torch.Tensor) -> dict:
    payload = json.loads(reference_path.read_text(encoding="utf-8"))
    packed = payload["annotations"][0]["segmentations"][frame_index]
    reference = np.stack([mask_util.decode(rle).astype(bool) for rle in packed])
    predicted = masks.numpy() > 0.5
    intersections = np.logical_and(predicted[:, None], reference[None]).sum(axis=(2, 3))
    unions = np.logical_or(predicted[:, None], reference[None]).sum(axis=(2, 3))
    iou = np.divide(intersections, unions, out=np.zeros_like(intersections, dtype=float), where=unions > 0)
    pred_indices, ref_indices = linear_sum_assignment(-iou)
    matched = iou[pred_indices, ref_indices]
    return {
        "reference_json": str(reference_path),
        "reference_pixels": reference.sum(axis=(1, 2)).tolist(),
        "iou_matrix": iou.tolist(),
        "matched_prediction_indices": pred_indices.tolist(),
        "matched_reference_indices": ref_indices.tolist(),
        "matched_iou": matched.tolist(),
        "mean_matched_iou": float(matched.mean()),
        "minimum_matched_iou": float(matched.min()),
    }


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tracker_root = args.repo / "SBeA_tracker" / "SBeA-Windows-main"
    yolact_root = tracker_root / "SocialBehaviorAtlas" / "train_utils" / "yolact"
    register_release_namespaces(tracker_root, yolact_root)

    from SocialBehaviorAtlas.train_utils.yolact.data.config import COCO_CLASSES, cfg
    from SocialBehaviorAtlas.train_utils.yolact.layers.output_utils import postprocess
    from SocialBehaviorAtlas.train_utils.yolact.utils.augmentations import FastBaseTransform
    from SocialBehaviorAtlas.train_utils.yolact.yolact import Yolact

    device = torch.device(args.device)
    # eval.py injects this runtime-only flag before calling postprocess.
    cfg.mask_proto_debug = False
    net = Yolact()
    state_dict, checkpoint_metadata = load_yolact_state_dict(args.checkpoint)
    load_result = net.load_state_dict(state_dict, strict=True)
    net.to(device).eval()
    net.detect.use_fast_nms = True
    net.detect.use_cross_class_nms = False

    bgr = read_frame(args.video, args.frame)
    height, width = bgr.shape[:2]
    frame_tensor = torch.from_numpy(bgr).to(device=device, dtype=torch.float32)
    transform = FastBaseTransform().to(device)
    batch = transform(frame_tensor.unsqueeze(0))
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.no_grad():
        raw_output = net(batch)
        classes, scores, boxes, masks = postprocess(
            raw_output,
            width,
            height,
            crop_masks=True,
            score_threshold=args.threshold,
        )
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started

    if classes.numel():
        order = torch.argsort(scores, descending=True)
        classes = classes[order].cpu()
        scores = scores[order].cpu()
        boxes = boxes[order].cpu()
        masks = masks[order].cpu()
    detections = []
    for index in range(classes.numel()):
        class_index = int(classes[index])
        detections.append(
            {
                "class_index": class_index,
                "class_name": COCO_CLASSES[class_index],
                "score": float(scores[index]),
                "box_xyxy": boxes[index].tolist(),
                "mask_pixels": int((masks[index] > 0.5).sum()),
            }
        )
    summary = {
        "video": str(args.video),
        "frame": args.frame,
        "checkpoint": str(args.checkpoint),
        "checkpoint_metadata": checkpoint_metadata,
        "load_result": str(load_result),
        "config": cfg.name,
        "input_size": [height, width],
        "network_input_size": list(batch.shape),
        "threshold": args.threshold,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "elapsed_seconds": elapsed,
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device),
        "detections": detections,
    }
    if args.reference_json is not None:
        if not detections:
            raise RuntimeError("Cannot compare an empty YOLACT++ result to the reference")
        summary["reference_comparison"] = compare_reference(args.reference_json, args.frame, masks)
    if not torch.isfinite(scores).all() or not torch.isfinite(boxes).all() or not torch.isfinite(masks).all():
        raise RuntimeError(f"Non-finite YOLACT++ output: {summary}")

    overlay = bgr.copy()
    colors = [(32, 80, 255), (255, 160, 32), (60, 210, 80), (220, 60, 200)]
    for index, detection in enumerate(detections[:20]):
        color = colors[index % len(colors)]
        mask = masks[index].numpy() > 0.5
        overlay[mask] = (0.55 * overlay[mask] + 0.45 * np.asarray(color)).astype(np.uint8)
        x1, y1, x2, y2 = [int(value) for value in detection["box_xyxy"]]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        label = f'{detection["class_name"]} {detection["score"]:.3f}'
        cv2.putText(overlay, label, (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    if not cv2.imwrite(str(args.output_dir / "yolact_frame_overlay.png"), overlay):
        raise RuntimeError("Cannot write YOLACT++ overlay")
    (args.output_dir / "yolact_frame_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if masks.numel():
        np.savez_compressed(
            args.output_dir / "yolact_frame_masks.npz",
            masks=(masks.numpy() > 0.5),
            classes=classes.numpy(),
            scores=scores.numpy(),
            boxes=boxes.numpy(),
        )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
