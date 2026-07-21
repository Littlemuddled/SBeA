"""VisTR 时序实例分割在公开 YTVIS 划分上的独立 GPU 评估。"""

from __future__ import annotations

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


def register_release_namespaces(tracker_root: Path, vistr_root: Path) -> None:
    """把发布版的嵌套源码注册为包，同时复用当前环境的 pycocotools ABI。"""

    import pycocotools._mask as compiled_mask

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
    sys.modules["SocialBehaviorAtlas.train_utils.vistr.pycocotools._mask"] = compiled_mask


def _decode_rle(value: dict[str, Any] | None) -> np.ndarray | None:
    if value is None:
        return None
    rle = dict(value)
    if isinstance(rle.get("counts"), str):
        rle["counts"] = rle["counts"].encode("ascii")
    decoded = mask_util.decode(rle).astype(bool)
    if decoded.ndim == 3:
        decoded = np.any(decoded, axis=2)
    return decoded


def _pairwise_iou(predicted: np.ndarray, target: np.ndarray) -> np.ndarray:
    intersection = np.logical_and(predicted[:, None], target[None]).sum(axis=(2, 3))
    union = np.logical_or(predicted[:, None], target[None]).sum(axis=(2, 3))
    return np.divide(
        intersection,
        union,
        out=np.zeros_like(intersection, dtype=np.float64),
        where=union > 0,
    )


def _overlay(frame: np.ndarray, predicted: np.ndarray, target: np.ndarray, title: str) -> np.ndarray:
    """绿色为公开真值边界，洋红为 VisTR 预测边界。"""

    result = frame.copy()
    pred_union = np.any(predicted, axis=0) if len(predicted) else np.zeros(frame.shape[:2], bool)
    gt_union = np.any(target, axis=0) if len(target) else np.zeros(frame.shape[:2], bool)
    tint = result.copy()
    tint[gt_union] = (30, 210, 50)
    tint[pred_union] = (210, 40, 210)
    result = cv2.addWeighted(result, 0.72, tint, 0.28, 0)
    for mask, color in [(gt_union, (30, 255, 30)), (pred_union, (255, 30, 255))]:
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(result, contours, -1, color, 2)
    cv2.rectangle(result, (0, 0), (result.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(
        result,
        title,
        (7, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return result


def _write_montage(frames: list[np.ndarray], output: Path) -> None:
    if not frames:
        raise RuntimeError("No VisTR evaluation frames were available for montage")
    width = 360
    resized = [cv2.resize(frame, (width, int(round(frame.shape[0] * width / frame.shape[1])))) for frame in frames]
    height = resized[0].shape[0]
    if any(frame.shape[:2] != (height, width) for frame in resized):
        resized = [cv2.resize(frame, (width, height)) for frame in resized]
    columns = 4
    blank = np.zeros_like(resized[0])
    rows = []
    for start in range(0, len(resized), columns):
        row = resized[start : start + columns]
        row += [blank] * (columns - len(row))
        rows.append(np.concatenate(row, axis=1))
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), np.concatenate(rows, axis=0)):
        raise RuntimeError(f"Cannot write VisTR evaluation montage: {output}")


def evaluate_vistr(
    *,
    repo: Path,
    checkpoint: Path,
    dataset_root: Path,
    split: str,
    output_root: Path,
    device_name: str,
    maximum_videos: int | None = None,
    maximum_frames: int | None = None,
) -> dict[str, Any]:
    """逐视频覆盖官方划分；尾部不足一个 clip 时显式重复最后帧并排除填充指标。"""

    if split not in {"valid", "test"}:
        raise ValueError("split must be valid or test")
    if maximum_videos is not None and maximum_videos < 1:
        raise ValueError("maximum_videos must be positive")
    if maximum_frames is not None and maximum_frames < 1:
        raise ValueError("maximum_frames must be positive")
    device = torch.device(device_name)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("VisTR evaluation requires CUDA")
    checkpoint = checkpoint.resolve()
    annotation_path = dataset_root / "annotations" / f"instances_{split}_sub.json"
    image_root = dataset_root / split / "JPEGImages"
    if not checkpoint.is_file() or not annotation_path.is_file() or not image_root.is_dir():
        raise FileNotFoundError(
            f"Missing checkpoint or public split: {checkpoint}, {annotation_path}, {image_root}"
        )

    tracker_root = repo.resolve() / "SBeA_tracker" / "SBeA-Windows-main"
    vistr_root = tracker_root / "SocialBehaviorAtlas" / "train_utils" / "vistr"
    register_release_namespaces(tracker_root, vistr_root)
    from SocialBehaviorAtlas.train_utils.vistr.models import build_model

    payload = json.loads(annotation_path.read_text(encoding="utf-8"))
    videos = payload.get("videos", [])
    annotations = payload.get("annotations", [])
    if maximum_videos is not None:
        videos = videos[:maximum_videos]
    if not videos:
        raise RuntimeError(f"No videos in {annotation_path}")
    tracks_by_video: dict[int, list[dict[str, Any]]] = {}
    for annotation in annotations:
        tracks_by_video.setdefault(int(annotation["video_id"]), []).append(annotation)

    saved = torch.load(checkpoint, map_location="cpu")
    if "args" not in saved or "model" not in saved:
        raise RuntimeError(f"VisTR checkpoint lacks args/model: {checkpoint}")
    model_args = saved["args"]
    model_args.device = device_name
    clip_length = int(model_args.num_frames)
    if int(model_args.num_queries) % clip_length:
        raise RuntimeError("VisTR num_queries is not divisible by num_frames")
    instance_count = int(model_args.num_queries) // clip_length
    model, _, _ = build_model(model_args)
    load_result = model.load_state_dict(saved["model"], strict=True)
    model.to(device).eval()
    transform = T.Compose(
        [
            T.Resize(360, max_size=640),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    output_root.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    matched_ious: list[float] = []
    matched_dices: list[float] = []
    matched_area_ratios: list[float] = []
    predicted_areas: list[int] = []
    target_areas: list[int] = []
    confidences: list[float] = []
    visualization_frames: list[np.ndarray] = []
    video_path = output_root / "vistr_validation_overlay.mp4"
    video_writer: cv2.VideoWriter | None = None
    processed_frames = 0
    predicted_instances = 0
    target_instances = 0
    empty_predictions = 0
    inference_seconds = 0.0
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()

    for video_number, video in enumerate(videos):
        names = list(video["file_names"])
        height, width = int(video["height"]), int(video["width"])
        tracks = tracks_by_video.get(int(video["id"]), [])
        for clip_start in range(0, len(names), clip_length):
            remaining = None if maximum_frames is None else maximum_frames - processed_frames
            if remaining is not None and remaining <= 0:
                break
            actual_count = min(clip_length, len(names) - clip_start)
            if remaining is not None:
                actual_count = min(actual_count, remaining)
            source_indices = list(range(clip_start, clip_start + actual_count))
            padded_indices = source_indices + [source_indices[-1]] * (clip_length - actual_count)
            bgr_frames: list[np.ndarray] = []
            tensors: list[torch.Tensor] = []
            for frame_index in padded_indices:
                path = image_root / names[frame_index]
                frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if frame is None:
                    raise RuntimeError(f"Cannot decode public VisTR frame: {path}")
                if frame.shape[:2] != (height, width):
                    raise RuntimeError(f"Frame dimensions differ from annotation: {path}")
                bgr_frames.append(frame)
                tensors.append(transform(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))))
            batch = torch.stack(tensors).to(device, non_blocking=True)
            torch.cuda.synchronize(device)
            tick = time.perf_counter()
            with torch.no_grad():
                outputs = model(batch)
            torch.cuda.synchronize(device)
            inference_seconds += time.perf_counter() - tick
            mask_logits = outputs["pred_masks"][0].reshape(
                clip_length, instance_count, outputs["pred_masks"].shape[-2], outputs["pred_masks"].shape[-1]
            )
            predicted_masks = (
                F.interpolate(
                    mask_logits.flatten(0, 1)[:, None],
                    (height, width),
                    mode="bilinear",
                    align_corners=False,
                )[:, 0]
                .sigmoid()
                .gt(0.5)
                .cpu()
                .numpy()
                .reshape(clip_length, instance_count, height, width)
            )
            scores = (
                outputs["pred_logits"].softmax(-1)[0, :, :-1]
                .max(-1).values.cpu().numpy().reshape(clip_length, instance_count)
            )
            for local_index, frame_index in enumerate(source_indices):
                predicted = predicted_masks[local_index]
                target_list = []
                for track in tracks:
                    segmentations = track.get("segmentations", [])
                    value = segmentations[frame_index] if frame_index < len(segmentations) else None
                    decoded = _decode_rle(value)
                    if decoded is not None and np.any(decoded):
                        target_list.append(decoded)
                target = (
                    np.stack(target_list)
                    if target_list
                    else np.empty((0, height, width), dtype=bool)
                )
                predicted_instances += len(predicted)
                target_instances += len(target)
                empty_predictions += int(np.count_nonzero(~predicted.reshape(len(predicted), -1).any(axis=1)))
                predicted_areas.extend(
                    int(value) for value in predicted.reshape(len(predicted), -1).sum(axis=1)
                )
                if len(target):
                    target_areas.extend(
                        int(value)
                        for value in target.reshape(len(target), -1).sum(axis=1)
                    )
                confidences.extend(float(value) for value in scores[local_index])
                frame_ious: list[float] = []
                frame_area_ratios: list[float] = []
                if len(target):
                    matrix = _pairwise_iou(predicted, target)
                    pred_indices, gt_indices = linear_sum_assignment(-matrix)
                    for pred_index, gt_index in zip(pred_indices, gt_indices):
                        iou = float(matrix[pred_index, gt_index])
                        intersection = np.logical_and(predicted[pred_index], target[gt_index]).sum()
                        dice = float(2 * intersection / max(predicted[pred_index].sum() + target[gt_index].sum(), 1))
                        matched_ious.append(iou)
                        matched_dices.append(dice)
                        frame_ious.append(iou)
                        ratio = float(
                            predicted[pred_index].sum()
                            / max(int(target[gt_index].sum()), 1)
                        )
                        matched_area_ratios.append(ratio)
                        frame_area_ratios.append(ratio)
                mean_iou = float(np.mean(frame_ious)) if frame_ious else float("nan")
                records.append(
                    {
                        "video_id": int(video["id"]),
                        "file_name": names[frame_index],
                        "frame_index": frame_index,
                        "target_instances": len(target),
                        "predicted_instances": len(predicted),
                        "mean_matched_iou": mean_iou,
                        "mean_matched_area_ratio": (
                            float(np.mean(frame_area_ratios))
                            if frame_area_ratios
                            else float("nan")
                        ),
                        "mean_confidence": float(scores[local_index].mean()),
                    }
                )
                shown = _overlay(
                    bgr_frames[local_index],
                    predicted,
                    target,
                    f"video {video['id']} frame {frame_index} | IoU {mean_iou:.3f} | GT green / pred magenta",
                )
                if len(visualization_frames) < 20:
                    visualization_frames.append(shown)
                if video_number == 0:
                    if video_writer is None:
                        video_writer = cv2.VideoWriter(
                            str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 6.0, (width, height)
                        )
                        if not video_writer.isOpened():
                            raise RuntimeError(f"Cannot open VisTR overlay video writer: {video_path}")
                    video_writer.write(shown)
                processed_frames += 1
        if maximum_frames is not None and processed_frames >= maximum_frames:
            break
    if video_writer is not None:
        video_writer.release()
    if not matched_ious or processed_frames == 0:
        raise RuntimeError("VisTR evaluation produced no matched ground-truth instances")

    csv_path = output_root / "frame_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    montage_path = output_root / "vistr_gt_prediction_montage.jpg"
    _write_montage(visualization_frames, montage_path)
    ious = np.asarray(matched_ious, dtype=np.float64)
    area_ratios = np.asarray(matched_area_ratios, dtype=np.float64)
    confidence_array = np.asarray(confidences, dtype=np.float64)
    summary = {
        "success": True,
        "checkpoint": str(checkpoint),
        "checkpoint_epoch": saved.get("epoch"),
        "load_result": str(load_result),
        "dataset_root": str(dataset_root),
        "annotation": str(annotation_path),
        "split": split,
        "evaluation_policy": "non-overlapping clips; final clip repeats last frame and padded outputs are excluded",
        "video_count": min(len(videos), video_number + 1),
        "frame_count": processed_frames,
        "clip_length": clip_length,
        "model_instance_count": instance_count,
        "target_instance_count": target_instances,
        "predicted_instance_count": predicted_instances,
        "empty_prediction_count": empty_predictions,
        "mean_matched_iou": float(ious.mean()),
        "median_matched_iou": float(np.median(ious)),
        "mean_matched_dice": float(np.mean(matched_dices)),
        "matched_area_ratio": {
            "mean": float(area_ratios.mean()),
            "median": float(np.median(area_ratios)),
            "p05": float(np.quantile(area_ratios, 0.05)),
            "p95": float(np.quantile(area_ratios, 0.95)),
        },
        "mean_predicted_mask_area_px": float(np.mean(predicted_areas)),
        "mean_target_mask_area_px": float(np.mean(target_areas)),
        "recall_iou50": float(np.count_nonzero(ious >= 0.5) / max(target_instances, 1)),
        "recall_iou75": float(np.count_nonzero(ious >= 0.75) / max(target_instances, 1)),
        "precision_iou50": float(np.count_nonzero(ious >= 0.5) / max(predicted_instances, 1)),
        "precision_iou75": float(np.count_nonzero(ious >= 0.75) / max(predicted_instances, 1)),
        "mean_class_confidence": float(confidence_array.mean()),
        "confidence_saturation_rate_ge_0_99": float(
            np.mean(confidence_array >= 0.99)
        ),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device),
        "inference_seconds": inference_seconds,
        "inference_frames_per_second": processed_frames / inference_seconds,
        "elapsed_seconds": time.perf_counter() - started,
        "output_files": [csv_path.name, montage_path.name, video_path.name],
    }
    (output_root / "evaluation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
