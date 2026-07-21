#!/usr/bin/env python3
"""逐帧比较两个多相机SBeA分割JSON，并生成可人工查看的差异图。

该工具只做诊断，不把作者分割当成训练标签，也不修改任何推理结果。每帧先用
Hungarian最大IoU匹配实例，避免两个JSON中的实例顺序差异污染统计。
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
from pycocotools import mask as mask_util
from scipy.optimize import linear_sum_assignment

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--video-pattern", required=True)
    parser.add_argument("--camera-count", type=int, default=4)
    parser.add_argument("--frame-count", type=int, default=900)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def load_json(path: Path) -> list[list[dict[str, Any] | None]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    annotations = payload.get("annotations", [])
    if len(annotations) != 1:
        raise RuntimeError(f"分割JSON必须恰有一个annotation: {path}")
    frames = annotations[0].get("segmentations")
    if not isinstance(frames, list):
        raise RuntimeError(f"segmentations不是列表: {path}")
    return frames


def one_file(root: Path, camera: int) -> Path:
    matches = sorted((root / f"camera-{camera}").glob("*-correctedresult.json"))
    if len(matches) != 1:
        raise RuntimeError(f"camera-{camera} correctedresult数量不是1: {matches}")
    return matches[0]


def decode(rle: dict[str, Any] | None) -> np.ndarray:
    if rle is None:
        raise RuntimeError("发现None mask")
    value = dict(rle)
    if isinstance(value.get("counts"), str):
        value["counts"] = value["counts"].encode("ascii")
    mask = np.asarray(mask_util.decode(value), dtype=bool)
    if mask.ndim != 2 or not mask.any():
        raise RuntimeError("发现空或非二维mask")
    return mask


def pair_masks(candidate: list[dict[str, Any] | None], reference: list[dict[str, Any] | None]) -> tuple[float, float, float]:
    candidate_masks = [decode(value) for value in candidate]
    reference_masks = [decode(value) for value in reference]
    if len(candidate_masks) != len(reference_masks):
        raise RuntimeError(f"实例数不一致: {len(candidate_masks)} != {len(reference_masks)}")
    iou = np.zeros((len(candidate_masks), len(reference_masks)), dtype=np.float64)
    dice = np.zeros_like(iou)
    for left, candidate_mask in enumerate(candidate_masks):
        for right, reference_mask in enumerate(reference_masks):
            intersection = np.count_nonzero(candidate_mask & reference_mask)
            union = np.count_nonzero(candidate_mask | reference_mask)
            iou[left, right] = intersection / union if union else 0.0
            denominator = int(candidate_mask.sum()) + int(reference_mask.sum())
            dice[left, right] = 2.0 * intersection / denominator if denominator else 0.0
    rows, columns = linear_sum_assignment(-iou)
    area_ratios = [
        float(candidate_masks[row].sum()) / float(reference_masks[column].sum())
        for row, column in zip(rows, columns)
    ]
    return float(iou[rows, columns].mean()), float(dice[rows, columns].mean()), float(np.median(area_ratios))


def overlay(video: Path, candidate_frames: list[list[dict[str, Any] | None]], reference_frames: list[list[dict[str, Any] | None]], indices: list[int], output: Path) -> None:
    capture = cv2.VideoCapture(str(video))
    panels = []
    for frame_index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok or frame is None:
            raise RuntimeError(f"无法读取抽帧: {video} frame={frame_index}")
        candidate_mask = np.zeros(frame.shape[:2], dtype=bool)
        reference_mask = np.zeros_like(candidate_mask)
        for rle in candidate_frames[frame_index]:
            candidate_mask |= decode(rle)
        for rle in reference_frames[frame_index]:
            reference_mask |= decode(rle)
        panel = frame.copy()
        panel[candidate_mask] = (0.55 * panel[candidate_mask] + 0.45 * np.array([0, 0, 255])).astype(np.uint8)
        panel[reference_mask] = (0.55 * panel[reference_mask] + 0.45 * np.array([0, 255, 0])).astype(np.uint8)
        cv2.putText(panel, f"frame={frame_index} red=current green=author", (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        panels.append(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
    capture.release()
    figure, axes = plt.subplots(2, 3, figsize=(18, 10), constrained_layout=True)
    for axis, image in zip(axes.flat, panels):
        axis.imshow(image)
        axis.axis("off")
    figure.savefig(output, dpi=150)
    plt.close(figure)


def main() -> int:
    args = parse_args()
    args.candidate_root = args.candidate_root.resolve()
    args.reference_root = args.reference_root.resolve()
    args.output_root = args.output_root.resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    frame_indices = np.linspace(0, args.frame_count - 1, 6, dtype=int).tolist()
    for camera in range(args.camera_count):
        candidate_path = one_file(args.candidate_root, camera)
        reference_path = one_file(args.reference_root, camera)
        candidate_frames = load_json(candidate_path)
        reference_frames = load_json(reference_path)
        if len(candidate_frames) != args.frame_count or len(reference_frames) != args.frame_count:
            raise RuntimeError(f"camera-{camera}帧数不符: {len(candidate_frames)} / {len(reference_frames)}")
        metrics = [pair_masks(left, right) for left, right in zip(candidate_frames, reference_frames)]
        iou = np.asarray([value[0] for value in metrics])
        dice = np.asarray([value[1] for value in metrics])
        area = np.asarray([value[2] for value in metrics])
        video = Path(args.video_pattern.format(camera=camera)).resolve()
        visual = args.output_root / f"camera-{camera}_mask_overlay.png"
        overlay(video, candidate_frames, reference_frames, frame_indices, visual)
        records.append({
            "camera": f"camera-{camera}",
            "candidate": str(candidate_path),
            "reference": str(reference_path),
            "frame_count": args.frame_count,
            "mean_matched_iou": float(iou.mean()),
            "p05_matched_iou": float(np.percentile(iou, 5)),
            "mean_matched_dice": float(dice.mean()),
            "median_area_ratio_candidate_over_reference": float(np.median(area)),
            "frames_iou_below_0_5": int(np.count_nonzero(iou < 0.5)),
            "visual": str(visual),
        })
    with (args.output_root / "segmentation_mask_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    report = {
        "success": True,
        "candidate_root": str(args.candidate_root),
        "reference_root": str(args.reference_root),
        "camera_count": args.camera_count,
        "frame_count": args.frame_count,
        "mean_matched_iou": float(np.mean([value["mean_matched_iou"] for value in records])),
        "mean_matched_dice": float(np.mean([value["mean_matched_dice"] for value in records])),
        "cameras": records,
        "visual_outputs": [value["visual"] for value in records],
    }
    (args.output_root / "segmentation_mask_comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
