#!/usr/bin/env python3
"""Run the released VisTR checkpoint over a complete video in 9-frame clips."""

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
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as mask_util
from scipy.optimize import linear_sum_assignment
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sbea_linux.training.vistr_instances import validate_expected_instance_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--reference-json", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--expected-instance-count", type=int)
    parser.add_argument(
        "--mask-threshold",
        type=float,
        default=0.5,
        help="mask sigmoid二值化阈值；默认保持官方0.5，诊断适配可显式选择",
    )
    return parser.parse_args()


def register_release_namespaces(tracker_root: Path, vistr_root: Path) -> None:
    sys.path.insert(0, str(tracker_root))
    sys.path.insert(0, str(vistr_root))
    for module_name, module_path in {
        "SocialBehaviorAtlas": tracker_root / "SocialBehaviorAtlas",
        "SocialBehaviorAtlas.train_utils": tracker_root / "SocialBehaviorAtlas" / "train_utils",
        "SocialBehaviorAtlas.train_utils.vistr": vistr_root,
    }.items():
        module = types.ModuleType(module_name)
        module.__path__ = [str(module_path)]
        sys.modules[module_name] = module


def encode_mask(mask: np.ndarray) -> dict:
    encoded = mask_util.encode(np.asfortranarray(mask.astype(np.uint8)))
    encoded["counts"] = encoded["counts"].decode("ascii")
    return encoded


def pairwise_iou(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    intersection = np.logical_and(first[:, None], second[None]).sum(axis=(2, 3))
    union = np.logical_or(first[:, None], second[None]).sum(axis=(2, 3))
    return np.divide(intersection, union, out=np.zeros_like(intersection, dtype=float), where=union > 0)


def centroids(masks: np.ndarray) -> np.ndarray:
    result = np.empty((len(masks), 2), dtype=float)
    for index, mask in enumerate(masks):
        ys, xs = np.nonzero(mask)
        if not len(xs):
            raise RuntimeError(f"VisTR produced an empty instance mask at local index {index}")
        result[index] = (xs.mean(), ys.mean())
    return result


def temporal_order(previous: np.ndarray, current: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    iou = pairwise_iou(previous, current)
    distance = np.linalg.norm(centroids(previous)[:, None] - centroids(current)[None], axis=2)
    diagonal = float(np.hypot(*previous.shape[-2:]))
    quality = iou - 0.05 * distance / diagonal
    desired_indices, raw_indices = linear_sum_assignment(-quality)
    order = np.empty(len(current), dtype=int)
    order[desired_indices] = raw_indices
    return order, iou


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tracker_root = args.repo / "SBeA_tracker" / "SBeA-Windows-main"
    vistr_root = tracker_root / "SocialBehaviorAtlas" / "train_utils" / "vistr"
    register_release_namespaces(tracker_root, vistr_root)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    saved_args = checkpoint["args"]
    saved_args.device = args.device
    if saved_args.num_queries % saved_args.num_frames:
        raise RuntimeError("Checkpoint query count is not divisible by frame count")
    clip_length = int(saved_args.num_frames)
    instance_count = int(saved_args.num_queries // saved_args.num_frames)
    validate_expected_instance_count(instance_count, args.expected_instance_count)
    from models import build_model

    model, _, _ = build_model(saved_args)
    load_result = model.load_state_dict(checkpoint["model"], strict=True)
    device = torch.device(args.device)
    model.to(device).eval()
    transform = T.Compose(
        [
            T.Resize(300),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")
    video_frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if args.start_frame < 0 or args.start_frame >= video_frame_count:
        raise RuntimeError(
            f"start-frame {args.start_frame} outside video with {video_frame_count} frames"
        )
    capture.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)
    available_frames = video_frame_count - args.start_frame
    frame_count = available_frames if args.max_frames is None else min(available_frames, args.max_frames)
    if frame_count % clip_length:
        raise RuntimeError(
            f"Frame count {frame_count} is not divisible by checkpoint clip length {clip_length}; "
            "padding is intentionally not hidden"
        )
    reference_payload = None
    if args.reference_json is not None:
        reference_payload = json.loads(args.reference_json.read_text(encoding="utf-8"))["annotations"][0]["segmentations"]
        if len(reference_payload) < args.start_frame + frame_count:
            raise RuntimeError("Reference segmentation is shorter than the requested video")
        reference_payload = reference_payload[args.start_frame : args.start_frame + frame_count]

    raw_segmentations: list[list[dict]] = []
    corrected_segmentations: list[list[dict]] = []
    scores_all = np.empty((frame_count, instance_count), dtype=np.float32)
    matched_ious = np.empty((frame_count, instance_count), dtype=np.float32)
    matched_ious.fill(np.nan)
    temporal_orders = np.empty((frame_count, instance_count), dtype=np.int8)
    temporal_ious = np.empty((frame_count, instance_count, instance_count), dtype=np.float32)
    temporal_ious.fill(np.nan)
    previous_corrected = None
    height = width = None
    inference_seconds = 0.0
    started_total = time.perf_counter()

    for clip_start in range(0, frame_count, clip_length):
        rgb_frames = []
        for frame_index in range(clip_start, clip_start + clip_length):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Cannot read frame {frame_index}: {args.video}")
            rgb_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if height is None:
            height, width = rgb_frames[0].shape[:2]
        tensor = torch.stack([transform(Image.fromarray(frame)) for frame in rgb_frames]).to(device)
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        with torch.no_grad():
            output = model(tensor)
        torch.cuda.synchronize(device)
        inference_seconds += time.perf_counter() - started

        logits = output["pred_logits"].softmax(-1)[0, :, :-1]
        mask_logits = output["pred_masks"][0]
        masks = F.interpolate(
            mask_logits.reshape(clip_length, instance_count, mask_logits.shape[-2], mask_logits.shape[-1]),
            (height, width),
            mode="bilinear",
        ).sigmoid()
        if not 0.0 < args.mask_threshold < 1.0:
            raise ValueError("mask-threshold必须在(0,1)内")
        predicted = (masks > args.mask_threshold).cpu().numpy()
        scores = logits.reshape(clip_length, instance_count, logits.shape[-1]).max(-1).values.cpu().numpy()

        for local_index in range(clip_length):
            frame_index = clip_start + local_index
            raw = predicted[local_index]
            centroids(raw)
            raw_segmentations.append([encode_mask(mask) for mask in raw])
            if previous_corrected is None:
                order = np.arange(instance_count)
                temporal_iou = np.full((instance_count, instance_count), np.nan)
            else:
                order, temporal_iou = temporal_order(previous_corrected, raw)
            corrected = raw[order]
            corrected_segmentations.append([encode_mask(mask) for mask in corrected])
            temporal_orders[frame_index] = order
            temporal_ious[frame_index] = temporal_iou
            previous_corrected = corrected.copy()
            scores_all[frame_index] = scores[local_index]
            if reference_payload is not None:
                reference = np.stack(
                    [mask_util.decode(rle).astype(bool) for rle in reference_payload[frame_index]]
                )
                matrix = pairwise_iou(raw, reference)
                pred_indices, ref_indices = linear_sum_assignment(-matrix)
                matched_ious[frame_index, pred_indices] = matrix[pred_indices, ref_indices]
        if (clip_start + clip_length) % 90 == 0:
            print(f"processed_frames={clip_start + clip_length}/{frame_count}", flush=True)
    capture.release()

    stem = args.video.stem
    raw_path = args.output_dir / f"{stem}-rawresult.json"
    corrected_path = args.output_dir / f"{stem}-correctedresult.json"
    common = {
        "video": str(args.video),
        "height": height,
        "width": width,
        "frame_count": frame_count,
        "source_frame_start": args.start_frame,
        "source_frame_stop": args.start_frame + frame_count,
    }
    raw_path.write_text(
        json.dumps({**common, "annotations": [{"segmentations": raw_segmentations}]}, separators=(",", ":")),
        encoding="utf-8",
    )
    corrected_path.write_text(
        json.dumps({**common, "annotations": [{"segmentations": corrected_segmentations}]}, separators=(",", ":")),
        encoding="utf-8",
    )
    np.savez_compressed(
        args.output_dir / f"{stem}-vistr-diagnostics.npz",
        scores=scores_all,
        matched_ious=matched_ious,
        temporal_orders=temporal_orders,
        temporal_ious=temporal_ious,
    )
    finite_iou = matched_ious[np.isfinite(matched_ious)]
    summary = {
        **common,
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "load_result": str(load_result),
        "clip_length": clip_length,
        "instance_count": instance_count,
        "expected_instance_count": args.expected_instance_count,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "inference_seconds": inference_seconds,
        "elapsed_seconds": time.perf_counter() - started_total,
        "inference_frames_per_second": frame_count / inference_seconds,
        "score_mean": float(scores_all.mean()),
        "score_minimum": float(scores_all.min()),
        "empty_mask_count": 0,
        "temporal_order_change_frames": int(np.count_nonzero(np.any(temporal_orders[1:] != temporal_orders[:-1], axis=1))),
        "reference_json": str(args.reference_json) if args.reference_json is not None else None,
        "reference_matched_iou_mean": float(finite_iou.mean()) if len(finite_iou) else None,
        "reference_matched_iou_minimum": float(finite_iou.min()) if len(finite_iou) else None,
        "rawresult": str(raw_path),
        "correctedresult": str(corrected_path),
    }
    (args.output_dir / f"{stem}-vistr-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
