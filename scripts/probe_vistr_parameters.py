#!/usr/bin/env python3
"""在短片上诊断VisTR后处理参数，不修改训练权重或官方结果。

脚本一次完成GPU前向推理，然后扫描mask阈值、分数门限和跨帧匹配距离权重。
每个组合均保存JSON/CSV和人工可查看的叠加图，便于确认问题来自后处理还是模型。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import types
from pathlib import Path
from typing import Any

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
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=90)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--mask-thresholds", default="0.3,0.4,0.5,0.6,0.7")
    parser.add_argument("--score-thresholds", default="0.0,0.3,0.5,0.7")
    parser.add_argument("--distance-weights", default="0.0,0.05,0.1,0.2")
    return parser.parse_args()


def register_release_namespaces(repo: Path) -> None:
    tracker_root = repo / "SBeA_tracker" / "SBeA-Windows-main"
    vistr_root = tracker_root / "SocialBehaviorAtlas" / "train_utils" / "vistr"
    sys.path.insert(0, str(tracker_root))
    sys.path.insert(0, str(vistr_root))
    for name, path in {
        "SocialBehaviorAtlas": tracker_root / "SocialBehaviorAtlas",
        "SocialBehaviorAtlas.train_utils": tracker_root / "SocialBehaviorAtlas" / "train_utils",
        "SocialBehaviorAtlas.train_utils.vistr": vistr_root,
    }.items():
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module


def parse_float_list(value: str) -> list[float]:
    values = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not values:
        raise ValueError("参数列表不能为空")
    return values


def read_frames(video: Path, start: int, count: int) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"无法打开视频: {video}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames: list[np.ndarray] = []
    for index in range(count):
        ok, frame = capture.read()
        if not ok or frame is None:
            raise RuntimeError(f"无法读取视频帧: {video} frame={start + index}")
        frames.append(frame)
    capture.release()
    return frames


def decode_reference(path: Path, start: int, count: int) -> np.ndarray:
    payload = json.loads(path.read_text(encoding="utf-8"))
    packed = payload["annotations"][0]["segmentations"]
    result: list[np.ndarray] = []
    for frame_index in range(start, start + count):
        masks = []
        for rle in packed[frame_index]:
            if rle is None:
                raise RuntimeError(f"参考分割含空实例: frame={frame_index}")
            value = dict(rle)
            if isinstance(value.get("counts"), str):
                value["counts"] = value["counts"].encode("ascii")
            masks.append(mask_util.decode(value).astype(bool))
        result.append(np.stack(masks))
    return np.stack(result)


def pairwise_iou(predicted: np.ndarray, reference: np.ndarray) -> np.ndarray:
    intersection = np.logical_and(predicted[:, None], reference[None]).sum(axis=(2, 3))
    union = np.logical_or(predicted[:, None], reference[None]).sum(axis=(2, 3))
    return np.divide(intersection, union, out=np.zeros_like(intersection, dtype=float), where=union > 0)


def centroids(masks: np.ndarray) -> np.ndarray:
    result = np.zeros((len(masks), 2), dtype=float)
    for index, mask in enumerate(masks):
        ys, xs = np.nonzero(mask)
        if len(xs):
            result[index] = (xs.mean(), ys.mean())
    return result


def temporal_order(previous: np.ndarray, current: np.ndarray, distance_weight: float) -> np.ndarray:
    iou = pairwise_iou(previous, current)
    distance = np.linalg.norm(centroids(previous)[:, None] - centroids(current)[None], axis=2)
    diagonal = float(np.hypot(*previous.shape[-2:]))
    quality = iou - distance_weight * distance / diagonal
    desired, raw = linear_sum_assignment(-quality)
    order = np.empty(len(current), dtype=int)
    order[desired] = raw
    return order


def encode(mask: np.ndarray) -> dict[str, Any]:
    value = mask_util.encode(np.asfortranarray(mask.astype(np.uint8)))
    value["counts"] = value["counts"].decode("ascii")
    return value


def evaluate(
    masks: np.ndarray,
    scores: np.ndarray,
    reference: np.ndarray,
    mask_threshold: float,
    score_threshold: float,
    distance_weight: float,
) -> tuple[dict[str, Any], np.ndarray]:
    selected = masks >= mask_threshold
    selected = selected.copy()
    selected[scores < score_threshold] = False
    ordered = np.empty_like(selected)
    previous = None
    orders: list[np.ndarray] = []
    for frame_index, current in enumerate(selected):
        if previous is None:
            order = np.arange(current.shape[0])
        else:
            order = temporal_order(previous, current, distance_weight)
        corrected = current[order]
        ordered[frame_index] = corrected
        orders.append(order)
        previous = corrected

    matched: list[float] = []
    dice: list[float] = []
    area_ratio: list[float] = []
    recall50 = 0
    recall75 = 0
    empty = int(np.count_nonzero(~ordered.any(axis=(2, 3))))
    for predicted, target in zip(ordered, reference):
        matrix = pairwise_iou(predicted, target)
        rows, columns = linear_sum_assignment(-matrix)
        values = matrix[rows, columns]
        matched.extend(values.tolist())
        recall50 += int(np.count_nonzero(values >= 0.5))
        recall75 += int(np.count_nonzero(values >= 0.75))
        for row, column in zip(rows, columns):
            intersection = np.count_nonzero(predicted[row] & target[column])
            denominator = int(predicted[row].sum()) + int(target[column].sum())
            dice.append(2.0 * intersection / denominator if denominator else 0.0)
            area_ratio.append(float(predicted[row].sum()) / float(target[column].sum()))
    total = max(1, reference.shape[0] * reference.shape[1])
    report = {
        "mask_threshold": mask_threshold,
        "score_threshold": score_threshold,
        "distance_weight": distance_weight,
        "frame_count": int(reference.shape[0]),
        "instance_count": int(reference.shape[1]),
        "mean_matched_iou": float(np.mean(matched)),
        "p05_matched_iou": float(np.percentile(matched, 5)),
        "mean_matched_dice": float(np.mean(dice)),
        "recall_iou50": recall50 / total,
        "recall_iou75": recall75 / total,
        "median_area_ratio": float(np.median(area_ratio)),
        "empty_mask_count": empty,
        "fraction_queries_below_score": float(np.mean(scores < score_threshold)),
        "temporal_order_change_frames": int(sum(np.any(orders[i] != orders[i - 1]) for i in range(1, len(orders)))),
    }
    return report, ordered


def save_overlay(path: Path, frames: list[np.ndarray], predicted: np.ndarray, reference: np.ndarray, indices: list[int], title: str) -> None:
    panels = []
    for index in indices:
        panel = frames[index].copy()
        for mask in reference[index]:
            panel[mask] = (0.55 * panel[mask] + 0.45 * np.array([0, 180, 0])).astype(np.uint8)
        for mask in predicted[index]:
            panel[mask] = (0.55 * panel[mask] + 0.45 * np.array([0, 0, 255])).astype(np.uint8)
        cv2.putText(panel, title + f" frame={index}", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
        panels.append(panel)
    rows = []
    for start in range(0, len(panels), 3):
        row = panels[start : start + 3]
        while len(row) < 3:
            row.append(np.zeros_like(panels[0]))
        rows.append(np.concatenate(row, axis=1))
    if not cv2.imwrite(str(path), np.concatenate(rows, axis=0)):
        raise RuntimeError(f"无法写入可视化: {path}")


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    register_release_namespaces(args.repo.resolve())
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    saved_args = checkpoint["args"]
    saved_args.device = args.device
    clip_length = int(saved_args.num_frames)
    if args.max_frames % clip_length:
        raise ValueError(f"max-frames必须是checkpoint clip长度{clip_length}的整数倍")
    from models import build_model

    model, _, _ = build_model(saved_args)
    model.load_state_dict(checkpoint["model"], strict=True)
    device = torch.device(args.device)
    model.to(device).eval()
    frames = read_frames(args.video, args.start_frame, args.max_frames)
    reference = decode_reference(args.reference_json, args.start_frame, args.max_frames)
    transform = T.Compose([T.Resize(300), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    mask_logits: list[np.ndarray] = []
    scores_all: list[np.ndarray] = []
    started = time.perf_counter()
    for clip_start in range(0, args.max_frames, clip_length):
        tensor = torch.stack([transform(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))) for frame in frames[clip_start : clip_start + clip_length]]).to(device)
        with torch.no_grad():
            output = model(tensor)
        logits = output["pred_logits"].softmax(-1)[0, :, :-1]
        logits = logits.reshape(clip_length, -1, logits.shape[-1]).max(-1).values
        current_logits = output["pred_masks"][0]
        current_logits = F.interpolate(current_logits.reshape(clip_length, -1, current_logits.shape[-2], current_logits.shape[-1]), frames[0].shape[:2], mode="bilinear")
        mask_logits.append(current_logits.sigmoid().float().cpu().numpy())
        scores_all.append(logits.float().cpu().numpy())
        print(f"forward_frames={clip_start + clip_length}/{args.max_frames}", flush=True)
    masks = np.concatenate(mask_logits, axis=0)
    scores = np.concatenate(scores_all, axis=0)
    rows: list[dict[str, Any]] = []
    mask_thresholds = parse_float_list(args.mask_thresholds)
    score_thresholds = parse_float_list(args.score_thresholds)
    distance_weights = parse_float_list(args.distance_weights)
    sample_indices = np.linspace(0, args.max_frames - 1, 6, dtype=int).tolist()
    for mask_threshold in mask_thresholds:
        for score_threshold in score_thresholds:
            for distance_weight in distance_weights:
                report, ordered = evaluate(masks, scores, reference, mask_threshold, score_threshold, distance_weight)
                report["elapsed_forward_seconds"] = time.perf_counter() - started
                name = f"mask{mask_threshold:.2f}_score{score_threshold:.2f}_dist{distance_weight:.2f}".replace(".", "p")
                report["visual"] = str(args.output_root / f"{name}.png")
                save_overlay(args.output_root / f"{name}.png", frames, ordered, reference, sample_indices, name)
                (args.output_root / f"{name}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
                rows.append(report)
    rows.sort(key=lambda item: (item["mean_matched_iou"], item["mean_matched_dice"]), reverse=True)
    with (args.output_root / "parameter_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"success": True, "checkpoint": str(args.checkpoint), "video": str(args.video), "reference": str(args.reference_json), "device": str(device), "gpu": torch.cuda.get_device_name(device), "clip_length": clip_length, "frame_count": args.max_frames, "forward_seconds": time.perf_counter() - started, "best_by_iou": rows[0], "best_by_dice": max(rows, key=lambda item: item["mean_matched_dice"]), "combination_count": len(rows), "results_csv": str(args.output_root / "parameter_results.csv")}
    (args.output_root / "parameter_probe_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
