#!/usr/bin/env python3
"""Run the released YOLACT++ model on consecutive frames with mask tracking."""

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
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.inference.yolact_checkpoint import load_yolact_state_dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-json", type=Path)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--frame-count", type=int, default=9)
    parser.add_argument("--animal-count", type=int, required=True)
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--source-mining-mode",
        action="store_true",
        help="Record rejected frames and mine reliable contiguous COCA source ranges",
    )
    parser.add_argument("--minimum-valid-fraction", type=float, default=0.5)
    parser.add_argument("--minimum-valid-run-length", type=int, default=18)
    parser.add_argument("--maximum-source-mask-iou", type=float, default=0.05)
    return parser.parse_args()


def register_release_namespaces(tracker_root: Path, yolact_root: Path) -> None:
    dcn_root = yolact_root / "external" / "DCNv2"
    sys.path[:0] = [str(dcn_root), str(yolact_root), str(tracker_root)]
    for name, path in {
        "SocialBehaviorAtlas": tracker_root / "SocialBehaviorAtlas",
        "SocialBehaviorAtlas.train_utils": tracker_root / "SocialBehaviorAtlas" / "train_utils",
        "SocialBehaviorAtlas.train_utils.yolact": yolact_root,
    }.items():
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module


def encode_mask(mask: np.ndarray) -> dict:
    encoded = mask_util.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {"size": list(encoded["size"]), "counts": encoded["counts"].decode("ascii")}


def mask_iou(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    intersections = np.logical_and(left[:, None], right[None]).sum(axis=(2, 3))
    unions = np.logical_or(left[:, None], right[None]).sum(axis=(2, 3))
    return np.divide(intersections, unions, out=np.zeros_like(intersections, dtype=float), where=unions > 0)


def read_reference(path: Path, start: int, count: int) -> list[list[dict]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    selected = payload["annotations"][0]["segmentations"][start : start + count]
    if len(selected) != count:
        raise RuntimeError("Reference segmentation is shorter than requested clip")
    return selected


def contiguous_true_ranges(values: list[bool]) -> list[list[int]]:
    """把逐帧有效标记转成不重叠的半开区间。"""

    ranges: list[list[int]] = []
    start = None
    for index, value in enumerate(values + [False]):
        if value and start is None:
            start = index
        elif not value and start is not None:
            ranges.append([start, index])
            start = None
    return ranges


def main() -> int:
    args = parse_args()
    if args.start_frame < 0 or args.frame_count < 1 or args.animal_count < 1:
        raise ValueError("Invalid frame range or animal count")
    if not 0 < args.minimum_valid_fraction <= 1:
        raise ValueError("minimum-valid-fraction must be in (0, 1]")
    if args.minimum_valid_run_length < 1:
        raise ValueError("minimum-valid-run-length must be positive")
    if not 0 <= args.maximum_source_mask_iou < 1:
        raise ValueError("maximum-source-mask-iou must be in [0, 1)")
    if args.source_mining_mode and args.reference_json:
        raise ValueError("reference-json is not supported with source-mining-mode")
    if not args.device.startswith("cuda:") or not torch.cuda.is_available():
        raise RuntimeError("Released YOLACT++ video inference requires CUDA")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tracker_root = args.repo / "SBeA_tracker" / "SBeA-Windows-main"
    yolact_root = tracker_root / "SocialBehaviorAtlas" / "train_utils" / "yolact"
    register_release_namespaces(tracker_root, yolact_root)
    from SocialBehaviorAtlas.train_utils.yolact.data.config import cfg
    from SocialBehaviorAtlas.train_utils.yolact.layers.output_utils import postprocess
    from SocialBehaviorAtlas.train_utils.yolact.utils.augmentations import FastBaseTransform
    from SocialBehaviorAtlas.train_utils.yolact.yolact import Yolact

    device = torch.device(args.device)
    cfg.mask_proto_debug = False
    net = Yolact()
    state, checkpoint_metadata = load_yolact_state_dict(args.checkpoint)
    load_result = net.load_state_dict(state, strict=True)
    net.to(device).eval()
    net.detect.use_fast_nms = True
    net.detect.use_cross_class_nms = False
    transform = FastBaseTransform().to(device)

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")
    source_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if args.start_frame + args.frame_count > source_frames:
        raise RuntimeError("Requested clip extends beyond the source video")
    capture.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)

    raw_frames: list[list[dict | None]] = []
    corrected_frames: list[list[dict | None]] = []
    corrected_masks: list[np.ndarray | None] = []
    diagnostics = []
    overlay_frames = []
    previous: np.ndarray | None = None
    height = width = None
    torch.cuda.reset_peak_memory_stats(device)
    total_started = time.perf_counter()
    for local_index in range(args.frame_count):
        ok, bgr = capture.read()
        if not ok:
            capture.release()
            raise RuntimeError(f"Cannot read source frame {args.start_frame + local_index}")
        if height is None:
            height, width = bgr.shape[:2]
        elif bgr.shape[:2] != (height, width):
            raise RuntimeError("Video dimensions change")
        tensor = torch.from_numpy(bgr).to(device=device, dtype=torch.float32)
        batch = transform(tensor.unsqueeze(0))
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        with torch.no_grad():
            output = net(batch)
            classes, scores, boxes, masks = postprocess(
                output, width, height, crop_masks=True, score_threshold=args.threshold
            )
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        if not torch.isfinite(scores).all() or not torch.isfinite(boxes).all():
            raise RuntimeError(f"Non-finite YOLACT++ output at frame {local_index}")
        # YOLACT保留81类作者分类头，SBeA鼠实例固定映射到第一个前景通道(class 0)。
        # 其他COCO类候选不能为了凑够动物数混进伪标签。
        mouse_indices = torch.nonzero(classes == 0, as_tuple=False).flatten()
        rejection_reason = None
        rejection_code = None
        scores_np = boxes_np = masks_np = None
        pairwise_iou_max = None
        if mouse_indices.numel() < args.animal_count:
            rejection_code = "insufficient_mouse_detections"
            rejection_reason = (
                f"mouse_detection_count={mouse_indices.numel()} < {args.animal_count}"
            )
        else:
            selected_order = torch.argsort(scores[mouse_indices], descending=True)[
                : args.animal_count
            ]
            order = mouse_indices[selected_order]
            scores_np = scores[order].detach().cpu().numpy()
            boxes_np = boxes[order].detach().cpu().numpy()
            masks_np = masks[order].detach().cpu().numpy() > 0.5
            if np.any(masks_np.sum(axis=(1, 2)) == 0):
                rejection_code = "empty_selected_mask"
                rejection_reason = "empty_selected_mask"
            elif args.animal_count > 1:
                pairwise = mask_iou(masks_np, masks_np)
                pairwise_iou_max = float(pairwise[~np.eye(args.animal_count, dtype=bool)].max())
                if args.source_mining_mode and pairwise_iou_max > args.maximum_source_mask_iou:
                    rejection_code = "source_masks_overlap"
                    rejection_reason = (
                        f"pairwise_mask_iou={pairwise_iou_max:.6f} > "
                        f"{args.maximum_source_mask_iou:.6f}"
                    )
        if rejection_reason is not None:
            if not args.source_mining_mode:
                raise RuntimeError(
                    f"Frame {local_index} is not a complete {args.animal_count}-animal "
                    f"YOLACT result: {rejection_reason}"
                )
            previous = None
            raw_frames.append([None] * args.animal_count)
            corrected_frames.append([None] * args.animal_count)
            corrected_masks.append(None)
            overlay = bgr.copy()
            cv2.rectangle(overlay, (0, 0), (width, 46), (0, 0, 0), -1)
            cv2.putText(
                overlay,
                f"REJECTED COCA SOURCE | {rejection_reason}",
                (10, 31),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (30, 30, 255),
                2,
                cv2.LINE_AA,
            )
            overlay_frames.append(overlay)
            diagnostics.append(
                {
                    "source_frame": args.start_frame + local_index,
                    "valid_source_frame": False,
                    "rejection_code": rejection_code,
                    "rejection_reason": rejection_reason,
                    "detection_count": int(classes.numel()),
                    "mouse_detection_count": int(mouse_indices.numel()),
                    "pairwise_mask_iou_max": pairwise_iou_max,
                    "selected_scores": [],
                    "selected_mask_pixels": [],
                    "tracking_iou": None,
                    "elapsed_seconds": elapsed,
                }
            )
            continue
        assert scores_np is not None and boxes_np is not None and masks_np is not None
        raw_rles = [encode_mask(mask) for mask in masks_np]
        raw_frames.append(raw_rles)
        assignment_iou = None
        if previous is None:
            centers_x = (boxes_np[:, 0] + boxes_np[:, 2]) * 0.5
            permutation = np.argsort(centers_x)
        else:
            iou = mask_iou(previous, masks_np)
            rows, cols = linear_sum_assignment(-iou)
            if not np.array_equal(rows, np.arange(args.animal_count)):
                raise RuntimeError(f"Unexpected assignment rows: {rows}")
            permutation = cols
            assignment_iou = iou[rows, cols].tolist()
        tracked = masks_np[permutation]
        previous = tracked
        corrected_masks.append(tracked)
        corrected_frames.append([encode_mask(mask) for mask in tracked])
        selected_scores = scores_np[permutation]
        overlay = bgr.copy()
        for animal, color in enumerate(((40, 90, 255), (255, 170, 30), (50, 210, 90), (220, 60, 210))):
            if animal >= args.animal_count:
                break
            mask = tracked[animal]
            overlay[mask] = (overlay[mask] * 0.55 + np.asarray(color) * 0.45).astype(np.uint8)
            cv2.putText(overlay, f"track {animal} {selected_scores[animal]:.3f}",
                        (20, 35 + animal * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
        overlay_frames.append(overlay)
        diagnostics.append({
            "source_frame": args.start_frame + local_index,
            "valid_source_frame": True,
            "rejection_code": None,
            "rejection_reason": None,
            "detection_count": int(classes.numel()),
            "mouse_detection_count": int(mouse_indices.numel()),
            "pairwise_mask_iou_max": pairwise_iou_max,
            "selected_scores": selected_scores.tolist(),
            "selected_mask_pixels": tracked.sum(axis=(1, 2)).tolist(),
            "tracking_iou": assignment_iou,
            "elapsed_seconds": elapsed,
        })
    capture.release()
    total_elapsed = time.perf_counter() - total_started
    valid_flags = [item is not None for item in corrected_masks]
    all_valid_ranges = contiguous_true_ranges(valid_flags)
    valid_ranges = [
        value
        for value in all_valid_ranges
        if value[1] - value[0] >= args.minimum_valid_run_length
    ]
    valid_frame_count = sum(valid_flags)
    valid_fraction = valid_frame_count / args.frame_count
    if args.source_mining_mode:
        if valid_fraction < args.minimum_valid_fraction:
            raise RuntimeError(
                f"COCA source valid fraction {valid_fraction:.6f} is below "
                f"{args.minimum_valid_fraction:.6f}"
            )
        if not valid_ranges:
            raise RuntimeError(
                f"COCA source has no contiguous run of {args.minimum_valid_run_length} frames"
            )

    reference_metrics = None
    if args.reference_json:
        reference = read_reference(args.reference_json, args.start_frame, args.frame_count)
        per_frame = []
        for index, packed in enumerate(reference):
            ref_masks = []
            for rle in packed:
                item = dict(rle)
                if isinstance(item["counts"], str):
                    item["counts"] = item["counts"].encode("ascii")
                ref_masks.append(mask_util.decode(item).astype(bool))
            iou = mask_iou(corrected_masks[index], np.stack(ref_masks))
            rows, cols = linear_sum_assignment(-iou)
            per_frame.append(iou[rows, cols].tolist())
        values = np.asarray(per_frame)
        reference_metrics = {
            "path": str(args.reference_json), "per_frame_matched_iou": per_frame,
            "mean_matched_iou": float(values.mean()), "minimum_matched_iou": float(values.min())
        }

    video_record = {"id": 1, "width": width, "height": height, "length": args.frame_count,
                    "file_names": [f"{index:06d}.jpg" for index in range(args.frame_count)]}
    for name, frames in (("rawresult", raw_frames), ("correctedresult", corrected_frames),
                         ("all_self_mask", corrected_frames)):
        payload = {"videos": [video_record], "annotations": [{"id": 1, "video_id": 1,
                    "segmentations": frames}]}
        (args.output_dir / f"{name}.json").write_text(
            json.dumps(payload, separators=(",", ":")), encoding="utf-8"
        )
    writer = cv2.VideoWriter(str(args.output_dir / "yolact_tracks.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps or 30.0, (width, height))
    if not writer.isOpened():
        raise RuntimeError("Cannot open YOLACT++ overlay writer")
    for frame in overlay_frames:
        writer.write(frame)
    writer.release()
    masks_array = np.zeros(
        (args.frame_count, args.animal_count, int(height), int(width)), dtype=bool
    )
    for index, item in enumerate(corrected_masks):
        if item is not None:
            masks_array[index] = item
    np.savez_compressed(
        args.output_dir / "yolact_masks.npz",
        masks=masks_array,
        valid_frames=np.asarray(valid_flags, dtype=bool),
    )
    valid_diagnostics = [item for item in diagnostics if item["valid_source_frame"]]
    rejection_counts: dict[str, int] = {}
    for item in diagnostics:
        reason = item["rejection_code"]
        if reason is not None:
            rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
    summary = {
        "success": True, "video": str(args.video), "checkpoint": str(args.checkpoint),
        "checkpoint_metadata": checkpoint_metadata,
        "load_result": str(load_result), "config": cfg.name, "device": str(device),
        "gpu": torch.cuda.get_device_name(device), "source_frame_start": args.start_frame,
        "frame_count": args.frame_count, "animal_count": args.animal_count,
        "height": height, "width": width, "threshold": args.threshold,
        "source_mining_mode": args.source_mining_mode,
        "minimum_valid_fraction": args.minimum_valid_fraction,
        "minimum_valid_run_length": args.minimum_valid_run_length,
        "maximum_source_mask_iou": args.maximum_source_mask_iou,
        "valid_frame_count": valid_frame_count,
        "invalid_frame_count": args.frame_count - valid_frame_count,
        "valid_fraction": valid_fraction,
        "all_valid_ranges": all_valid_ranges,
        "valid_ranges": valid_ranges,
        "eligible_valid_frame_count": sum(stop - start for start, stop in valid_ranges),
        "rejection_counts": rejection_counts,
        "elapsed_seconds": total_elapsed, "frames_per_second": args.frame_count / total_elapsed,
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device),
        "minimum_score": float(
            min(min(item["selected_scores"]) for item in valid_diagnostics)
        ),
        "minimum_mask_pixels": int(
            min(min(item["selected_mask_pixels"]) for item in valid_diagnostics)
        ),
        "diagnostics": diagnostics, "reference_comparison": reference_metrics,
        "output_files": ["rawresult.json", "correctedresult.json", "all_self_mask.json",
                         "yolact_tracks.mp4", "yolact_masks.npz"],
    }
    (args.output_dir / "yolact_video_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
