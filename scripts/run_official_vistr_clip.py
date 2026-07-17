#!/usr/bin/env python3
"""Run the released VisTR checkpoint on a real video clip and compare masks."""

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--reference-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def register_release_namespaces(tracker_root: Path, vistr_root: Path) -> None:
    sys.path.insert(0, str(tracker_root))
    sys.path.insert(0, str(vistr_root))
    namespace_paths = {
        "SocialBehaviorAtlas": tracker_root / "SocialBehaviorAtlas",
        "SocialBehaviorAtlas.train_utils": tracker_root / "SocialBehaviorAtlas" / "train_utils",
        "SocialBehaviorAtlas.train_utils.vistr": vistr_root,
    }
    for module_name, module_path in namespace_paths.items():
        module = types.ModuleType(module_name)
        module.__path__ = [str(module_path)]
        sys.modules[module_name] = module


def read_frames(video: Path, start: int, count: int) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    for frame_index in range(start, start + count):
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"Cannot read frame {frame_index} from {video}")
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    return frames


def decode_reference(path: Path, start: int, count: int) -> np.ndarray:
    payload = json.loads(path.read_text(encoding="utf-8"))
    annotations = payload["annotations"]
    if len(annotations) != 1:
        raise RuntimeError(f"Expected one packed annotation, got {len(annotations)}")
    packed = annotations[0]["segmentations"]
    decoded_frames = []
    for frame_index in range(start, start + count):
        frame_masks = []
        for rle in packed[frame_index]:
            if rle is None:
                frame_masks.append(None)
            else:
                frame_masks.append(mask_util.decode(rle).astype(bool))
        if any(mask is None for mask in frame_masks):
            raise RuntimeError(f"Reference contains an empty mask at frame {frame_index}")
        decoded_frames.append(np.stack(frame_masks))
    return np.stack(decoded_frames)


def pairwise_iou(predicted: np.ndarray, reference: np.ndarray) -> np.ndarray:
    intersections = np.logical_and(predicted[:, None], reference[None]).sum(axis=(2, 3))
    unions = np.logical_or(predicted[:, None], reference[None]).sum(axis=(2, 3))
    return np.divide(intersections, unions, out=np.zeros_like(intersections, dtype=float), where=unions > 0)


def save_overlay(
    output_path: Path,
    rgb_frames: list[np.ndarray],
    predicted: np.ndarray,
    reference: np.ndarray,
    assignments: list[list[int]],
) -> None:
    colors = np.asarray([[255, 72, 72], [72, 180, 255]], dtype=np.uint8)
    rows = []
    for frame_index, frame in enumerate(rgb_frames):
        pred_panel = frame.copy()
        ref_panel = frame.copy()
        for pred_index, ref_index in enumerate(assignments[frame_index]):
            pred_mask = predicted[frame_index, pred_index]
            ref_mask = reference[frame_index, ref_index]
            pred_panel[pred_mask] = (0.55 * pred_panel[pred_mask] + 0.45 * colors[ref_index]).astype(np.uint8)
            ref_panel[ref_mask] = (0.55 * ref_panel[ref_mask] + 0.45 * colors[ref_index]).astype(np.uint8)
        pred_panel = cv2.cvtColor(pred_panel, cv2.COLOR_RGB2BGR)
        ref_panel = cv2.cvtColor(ref_panel, cv2.COLOR_RGB2BGR)
        cv2.putText(pred_panel, f"VisTR prediction frame {frame_index}", (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(ref_panel, f"Official corrected mask frame {frame_index}", (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        pair = np.concatenate([pred_panel, ref_panel], axis=1)
        scale = min(1.0, 1800.0 / pair.shape[1])
        rows.append(cv2.resize(pair, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
    montage = np.concatenate(rows, axis=0)
    if not cv2.imwrite(str(output_path), montage):
        raise RuntimeError(f"Cannot write overlay: {output_path}")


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
    num_instances = saved_args.num_queries // saved_args.num_frames
    from models import build_model

    model, _, _ = build_model(saved_args)
    load_result = model.load_state_dict(checkpoint["model"], strict=True)
    device = torch.device(args.device)
    model.to(device).eval()

    rgb_frames = read_frames(args.video, args.start_frame, saved_args.num_frames)
    height, width = rgb_frames[0].shape[:2]
    transform = T.Compose(
        [
            T.Resize(300),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    tensor = torch.stack([transform(Image.fromarray(frame)) for frame in rgb_frames]).to(device)
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.no_grad():
        output = model(tensor)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started

    logits = output["pred_logits"].softmax(-1)[0, :, :-1]
    mask_logits = output["pred_masks"][0]
    masks = F.interpolate(
        mask_logits.reshape(saved_args.num_frames, num_instances, mask_logits.shape[-2], mask_logits.shape[-1]),
        (height, width),
        mode="bilinear",
    ).sigmoid()
    predicted = (masks > 0.5).cpu().numpy()
    scores = logits.reshape(saved_args.num_frames, num_instances, logits.shape[-1]).max(-1).values.cpu().numpy()
    reference = decode_reference(args.reference_json, args.start_frame, saved_args.num_frames)
    if reference.shape != predicted.shape:
        raise RuntimeError(f"Mask shape mismatch: prediction {predicted.shape}, reference {reference.shape}")

    frame_metrics = []
    assignments = []
    for local_index in range(saved_args.num_frames):
        matrix = pairwise_iou(predicted[local_index], reference[local_index])
        pred_indices, ref_indices = linear_sum_assignment(-matrix)
        assignment = np.full(num_instances, -1, dtype=int)
        assignment[pred_indices] = ref_indices
        assignments.append(assignment.tolist())
        frame_metrics.append(
            {
                "frame": args.start_frame + local_index,
                "iou_matrix": matrix.tolist(),
                "assignment": assignment.tolist(),
                "matched_iou": matrix[pred_indices, ref_indices].tolist(),
                "scores": scores[local_index].tolist(),
                "predicted_pixels": predicted[local_index].sum(axis=(1, 2)).tolist(),
                "reference_pixels": reference[local_index].sum(axis=(1, 2)).tolist(),
            }
        )
    matched = np.asarray([item["matched_iou"] for item in frame_metrics])
    summary = {
        "video": str(args.video),
        "reference_json": str(args.reference_json),
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "load_result": str(load_result),
        "start_frame": args.start_frame,
        "frames": saved_args.num_frames,
        "instances": num_instances,
        "original_size": [height, width],
        "transformed_size": list(tensor.shape[-2:]),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "elapsed_seconds": elapsed,
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device),
        "mean_matched_iou": float(matched.mean()),
        "minimum_matched_iou": float(matched.min()),
        "frame_metrics": frame_metrics,
    }
    if not np.isfinite(matched).all() or not predicted.any():
        raise RuntimeError(f"Invalid non-finite or empty output: {summary}")
    (args.output_dir / "vistr_clip_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        args.output_dir / "vistr_clip_masks.npz",
        predicted=predicted,
        reference=reference,
        scores=scores,
    )
    save_overlay(args.output_dir / "vistr_clip_overlay.png", rgb_frames, predicted, reference, assignments)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
