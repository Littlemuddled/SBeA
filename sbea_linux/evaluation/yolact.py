"""在公开 COCO-frame split 上评估 YOLACT++ 分割，而不只报告训练损失。"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import time
import types
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from pycocotools import mask as mask_util
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from scipy.optimize import linear_sum_assignment

from sbea_linux.inference.yolact_checkpoint import load_yolact_state_dict


def register_yolact(repo: Path) -> None:
    tracker = repo / "SBeA_tracker" / "SBeA-Windows-main"
    yolact = tracker / "SocialBehaviorAtlas" / "train_utils" / "yolact"
    sys.path[:0] = [str(yolact / "external" / "DCNv2"), str(yolact), str(tracker)]
    for name, path in {
        "SocialBehaviorAtlas": tracker / "SocialBehaviorAtlas",
        "SocialBehaviorAtlas.train_utils": tracker / "SocialBehaviorAtlas" / "train_utils",
        "SocialBehaviorAtlas.train_utils.yolact": yolact,
    }.items():
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module


def _encoded(mask: np.ndarray) -> dict[str, Any]:
    rle = mask_util.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {"size": list(rle["size"]), "counts": rle["counts"].decode("ascii")}


def _montage(tiles: list[np.ndarray], output: Path) -> None:
    columns = 3
    target_width = 480
    resized = [
        cv2.resize(
            tile,
            (target_width, max(1, round(tile.shape[0] * target_width / tile.shape[1]))),
        )
        for tile in tiles
    ]
    height = min(tile.shape[0] for tile in resized)
    resized = [cv2.resize(tile, (target_width, height)) for tile in resized]
    blank = np.zeros_like(resized[0])
    rows = []
    for start in range(0, len(resized), columns):
        row = resized[start : start + columns]
        row += [blank] * (columns - len(row))
        rows.append(np.concatenate(row, axis=1))
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), np.concatenate(rows, axis=0)):
        raise RuntimeError(f"Cannot write YOLACT evaluation montage: {output}")


def evaluate_yolact(
    *,
    repo: Path,
    checkpoint: Path,
    image_root: Path,
    annotation: Path,
    output_root: Path,
    device_name: str,
    threshold: float,
    maximum_detections: int,
    batch_size: int,
    montage_count: int,
) -> dict[str, Any]:
    if not 0 < threshold < 1 or min(maximum_detections, batch_size, montage_count) < 1:
        raise ValueError("Invalid evaluation threshold/count")
    register_yolact(repo)
    from SocialBehaviorAtlas.train_utils.yolact.data.config import cfg
    from SocialBehaviorAtlas.train_utils.yolact.layers.output_utils import postprocess
    from SocialBehaviorAtlas.train_utils.yolact.utils.augmentations import FastBaseTransform
    from SocialBehaviorAtlas.train_utils.yolact.yolact import Yolact

    coco = COCO(str(annotation))
    image_ids = sorted(coco.getImgIds())
    if not image_ids:
        raise RuntimeError("YOLACT evaluation split is empty")
    device = torch.device(device_name)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("YOLACT full evaluation requires CUDA")
    cfg.mask_proto_debug = False
    model = Yolact()
    state_dict, checkpoint_metadata = load_yolact_state_dict(checkpoint)
    load_result = model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    model.detect.use_fast_nms = True
    model.detect.use_cross_class_nms = False
    transform = FastBaseTransform().to(device)

    detections: list[dict[str, Any]] = []
    matched_iou_by_gt: list[float] = []
    prediction_counts = []
    montage_ids = set(
        image_ids[index]
        for index in np.linspace(0, len(image_ids) - 1, min(montage_count, len(image_ids)), dtype=int)
    )
    montage_tiles: list[np.ndarray] = []
    elapsed_inference = 0.0
    torch.cuda.reset_peak_memory_stats(device)
    for batch_start in range(0, len(image_ids), batch_size):
        selected_ids = image_ids[batch_start : batch_start + batch_size]
        metadata = coco.loadImgs(selected_ids)
        frames = [cv2.imread(str(image_root / item["file_name"])) for item in metadata]
        if any(frame is None for frame in frames):
            raise RuntimeError(f"Cannot decode evaluation batch at {batch_start}")
        # 官方 split 分辨率固定；若后续自定义数据不同，明确退回单图而不是错误堆叠。
        shapes = {frame.shape for frame in frames}
        if len(shapes) != 1 and len(frames) > 1:
            raise RuntimeError(f"Mixed image shapes inside evaluation batch: {shapes}")
        tensor = torch.from_numpy(np.stack(frames)).to(device=device, dtype=torch.float32)
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        with torch.no_grad():
            raw = model(transform(tensor))
        torch.cuda.synchronize(device)
        elapsed_inference += time.perf_counter() - started
        for batch_index, (image_id, item, frame) in enumerate(
            zip(selected_ids, metadata, frames)
        ):
            classes, scores, _, masks = postprocess(
                raw,
                int(item["width"]),
                int(item["height"]),
                batch_idx=batch_index,
                crop_masks=True,
                score_threshold=threshold,
            )
            keep = torch.nonzero(classes == 0, as_tuple=False).flatten()
            if keep.numel():
                order = torch.argsort(scores[keep], descending=True)[:maximum_detections]
                keep = keep[order]
                selected_scores = scores[keep].detach().cpu().numpy()
                selected_masks = masks[keep].detach().cpu().numpy() > 0.5
            else:
                selected_scores = np.empty(0, dtype=np.float32)
                selected_masks = np.empty(
                    (0, int(item["height"]), int(item["width"])), dtype=bool
                )
            prediction_counts.append(len(selected_masks))
            for score, mask in zip(selected_scores, selected_masks):
                detections.append(
                    {
                        "image_id": int(image_id),
                        "category_id": 1,
                        "segmentation": _encoded(mask),
                        "score": float(score),
                    }
                )
            gt_annotations = coco.loadAnns(coco.getAnnIds(imgIds=[image_id], catIds=[1]))
            gt_masks = [coco.annToMask(value).astype(bool) for value in gt_annotations]
            if not gt_masks:
                raise RuntimeError(f"Evaluation image {image_id} has no mouse ground truth")
            if len(selected_masks):
                gt = np.stack(gt_masks)
                intersections = np.logical_and(gt[:, None], selected_masks[None]).sum((2, 3))
                unions = np.logical_or(gt[:, None], selected_masks[None]).sum((2, 3))
                matrix = np.divide(
                    intersections,
                    unions,
                    out=np.zeros_like(intersections, dtype=np.float64),
                    where=unions > 0,
                )
                gt_indices, pred_indices = linear_sum_assignment(-matrix)
                matched = np.zeros(len(gt_masks), dtype=np.float64)
                matched[gt_indices] = matrix[gt_indices, pred_indices]
            else:
                matched = np.zeros(len(gt_masks), dtype=np.float64)
            matched_iou_by_gt.extend(matched.tolist())
            if image_id in montage_ids:
                overlay = frame.copy()
                gt_union = np.logical_or.reduce(gt_masks)
                overlay[gt_union] = (
                    0.55 * overlay[gt_union] + 0.45 * np.asarray((40, 220, 40))
                ).astype(np.uint8)
                if len(selected_masks):
                    predicted_union = np.logical_or.reduce(selected_masks)
                    overlay[predicted_union] = (
                        0.45 * overlay[predicted_union]
                        + 0.55 * np.asarray((220, 40, 220))
                    ).astype(np.uint8)
                cv2.rectangle(overlay, (0, 0), (overlay.shape[1], 34), (0, 0, 0), -1)
                cv2.putText(
                    overlay,
                    f"GT green | pred magenta | IoU {matched.mean():.3f}",
                    (7, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                montage_tiles.append(overlay)

    if not detections:
        raise RuntimeError("YOLACT evaluation produced no mouse detections")
    output_root.mkdir(parents=True, exist_ok=True)
    detections_path = output_root / "coco_segmentation_detections.json"
    detections_path.write_text(json.dumps(detections, separators=(",", ":")), encoding="utf-8")
    result = coco.loadRes(str(detections_path))
    evaluator = COCOeval(coco, result, "segm")
    evaluator.params.catIds = [1]
    evaluator.params.imgIds = image_ids
    capture = io.StringIO()
    with contextlib.redirect_stdout(capture):
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    stats = evaluator.stats.tolist()
    montage_path = output_root / "yolact_validation_gt_prediction_montage.jpg"
    _montage(montage_tiles, montage_path)
    matched_array = np.asarray(matched_iou_by_gt, dtype=np.float64)
    summary = {
        "success": True,
        "checkpoint": str(checkpoint),
        "checkpoint_metadata": checkpoint_metadata,
        "load_result": str(load_result),
        "annotation": str(annotation),
        "image_root": str(image_root),
        "image_count": len(image_ids),
        "ground_truth_instance_count": len(matched_array),
        "prediction_count": len(detections),
        "predictions_per_image": {
            "minimum": int(min(prediction_counts)),
            "maximum": int(max(prediction_counts)),
            "mean": float(np.mean(prediction_counts)),
        },
        "coco_segmentation": {
            "AP_50_95": stats[0],
            "AP_50": stats[1],
            "AP_75": stats[2],
            "AR_1": stats[6],
            "AR_10": stats[7],
            "raw_stats": stats,
            "summary_text": capture.getvalue(),
        },
        "hungarian_mask_iou": {
            "mean": float(matched_array.mean()),
            "median": float(np.median(matched_array)),
            "p05": float(np.quantile(matched_array, 0.05)),
            "recall_iou_50": float(np.mean(matched_array >= 0.5)),
            "recall_iou_75": float(np.mean(matched_array >= 0.75)),
        },
        "threshold": threshold,
        "maximum_detections_per_image": maximum_detections,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device),
        "inference_seconds": elapsed_inference,
        "frames_per_second": len(image_ids) / elapsed_inference,
        "output_files": [detections_path.name, montage_path.name],
    }
    (output_root / "evaluation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
