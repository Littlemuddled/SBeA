"""多套ReID协议的训练/评价结果严格聚合。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable

import cv2


def validate_reid_protocol_result(name: str, root: Path) -> dict[str, Any]:
    training_path = root / "training_summary.json"
    evaluation_path = root / "evaluation" / "evaluation_summary.json"
    if not training_path.is_file() or not evaluation_path.is_file():
        raise RuntimeError(f"ReID协议结果缺失: {name} {root}")
    training = json.loads(training_path.read_text(encoding="utf-8"))
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    if training.get("success") is not True or evaluation.get("success") is not True:
        raise RuntimeError(f"ReID协议未声明成功: {name}")
    if training.get("root_initialization_mode") != "imagenet_backbone_random_identity_head":
        raise RuntimeError(f"ReID协议不是ImageNet骨干初始化: {name}")
    if Path(evaluation["checkpoint"]).resolve() != (root / "best_model_state.pt").resolve():
        raise RuntimeError(f"ReID评价未使用valid最佳模型: {name}")
    if Path(evaluation["manifest"]).resolve() != Path(training["manifest"]).resolve():
        raise RuntimeError(f"ReID训练/评价manifest不一致: {name}")
    metrics = {
        "top1_accuracy": evaluation.get("top1_accuracy"),
        "top3_accuracy": evaluation.get("top3_accuracy"),
        "mean_confidence": evaluation.get("mean_confidence"),
    }
    for key, value in metrics.items():
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise RuntimeError(f"ReID指标无效: {name}.{key}={value!r}")
        metrics[key] = float(value)
    per_class = evaluation.get("per_class")
    if not isinstance(per_class, dict) or set(per_class) != set(evaluation.get("class_names", [])):
        raise RuntimeError(f"ReID per-class结果不完整: {name}")
    class_accuracies = [float(item["accuracy"]) for item in per_class.values()]
    if any(not math.isfinite(value) for value in class_accuracies):
        raise RuntimeError(f"ReID per-class含非有限数: {name}")
    metrics["macro_top1_accuracy"] = sum(class_accuracies) / len(class_accuracies)
    visual_files = []
    for relative in evaluation.get("output_files", []):
        path = evaluation_path.parent / relative
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            image = cv2.imread(str(path))
            if image is None or image.size == 0:
                raise RuntimeError(f"ReID可视化无法解码: {path}")
            visual_files.append(str(path))
    if len(visual_files) < 2:
        raise RuntimeError(f"ReID协议缺少混淆矩阵/错误样本图: {name}")
    return {
        "name": name,
        "success": True,
        "root": str(root),
        "split_policy": evaluation["split_policy"],
        "manifest": evaluation["manifest"],
        "image_count": int(evaluation["image_count"]),
        "epochs": int(training["epochs"]),
        "training_elapsed_seconds": float(training["elapsed_seconds"]),
        "best_val_accuracy_during_training": float(training["best_val_accuracy"]),
        "metrics": metrics,
        "per_class": per_class,
        "visual_files": visual_files,
    }


def build_reid_protocol_report(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    values = [dict(record) for record in records]
    if not values or len({record["name"] for record in values}) != len(values):
        raise ValueError("ReID protocol names must be non-empty and unique")
    paper_reference = 0.83256
    return {
        "success": all(record.get("success") is True for record in values),
        "protocol_count": len(values),
        "paper_single_image_macro_accuracy_reference": paper_reference,
        "paper_reference_scope_note": (
            "Source Data ten-mouse single-image macro accuracy; temporal short-clip and "
            "cross-session protocols are reported separately and are not silently pooled"
        ),
        "all_protocols_meet_paper_single_image_reference": all(
            record["metrics"]["macro_top1_accuracy"] >= paper_reference
            for record in values
        ),
        "records": values,
    }

