"""自定义动物ReID候选的valid-only选模与质量门禁。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable

import cv2


def _read_json(path: Path, context: str) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"{context}缺失或为空: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"{context}的JSON根节点不是对象: {path}")
    return value


def _finite_probability(value: Any, context: str) -> float:
    number = float(value)
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise RuntimeError(f"{context}必须是[0, 1]内有限数，实际为{value!r}")
    return number


def build_custom_reid_selection_report(
    candidates: Iterable[tuple[str, Path]], *, minimum_macro_top1: float
) -> dict[str, Any]:
    """在完全相同的valid manifest上选择宏平均Top-1最高的身份模型。

    输入只接受声明`split=val`的评价摘要，因此独立test结果从接口层面就不能参与选模。
    每个候选还必须保留训练摘要、训练超参数、checkpoint和可读评价图片。
    """

    threshold = _finite_probability(minimum_macro_top1, "minimum_macro_top1")
    records: list[dict[str, Any]] = []
    names: set[str] = set()
    manifests: set[str] = set()
    class_orders: set[tuple[str, ...]] = set()
    for raw_name, raw_summary in candidates:
        name = raw_name.strip()
        if not name or name in names:
            raise ValueError(f"ReID候选名称为空或重复: {raw_name!r}")
        names.add(name)
        summary_path = raw_summary.resolve()
        summary = _read_json(summary_path, f"ReID候选{name}评价摘要")
        if summary.get("success") is not True or summary.get("split") != "val":
            raise RuntimeError(f"ReID候选{name}不是成功的valid评价")
        class_names = summary.get("class_names")
        per_class = summary.get("per_class")
        if (
            not isinstance(class_names, list)
            or len(class_names) < 2
            or len(set(class_names)) != len(class_names)
            or not isinstance(per_class, dict)
            or set(per_class) != set(class_names)
        ):
            raise RuntimeError(f"ReID候选{name}的身份类别或逐类指标无效")
        class_orders.add(tuple(str(value) for value in class_names))
        macro_values = [
            _finite_probability(per_class[value].get("accuracy"), f"{name}/{value} accuracy")
            for value in class_names
        ]
        metrics = {
            "macro_top1_accuracy": float(sum(macro_values) / len(macro_values)),
            "top1_accuracy": _finite_probability(
                summary.get("top1_accuracy"), f"{name} top1_accuracy"
            ),
            "top3_accuracy": _finite_probability(
                summary.get("top3_accuracy"), f"{name} top3_accuracy"
            ),
        }
        manifest = Path(str(summary.get("manifest", ""))).resolve()
        checkpoint = Path(str(summary.get("checkpoint", ""))).resolve()
        if not manifest.is_file() or not checkpoint.is_file() or checkpoint.stat().st_size == 0:
            raise RuntimeError(f"ReID候选{name}的manifest或checkpoint缺失")
        manifests.add(str(manifest))
        training_summary_path = checkpoint.parent / "training_summary.json"
        training = _read_json(training_summary_path, f"ReID候选{name}训练摘要")
        hyperparameters = training.get("training_hyperparameters")
        if training.get("success") is not True or not isinstance(hyperparameters, dict):
            raise RuntimeError(f"ReID候选{name}缺少成功训练摘要或完整超参数")
        output_files = summary.get("output_files")
        if not isinstance(output_files, list) or not output_files:
            raise RuntimeError(f"ReID候选{name}没有声明评价输出")
        outputs = [summary_path.parent / str(value) for value in output_files]
        if any(not path.is_file() or path.stat().st_size == 0 for path in outputs):
            raise RuntimeError(f"ReID候选{name}存在缺失或空评价输出")
        image_outputs = [
            path for path in outputs
            if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
        ]
        if not image_outputs:
            raise RuntimeError(f"ReID候选{name}没有人可读评价图片")
        if any(cv2.imread(str(path), cv2.IMREAD_COLOR) is None for path in image_outputs):
            raise RuntimeError(f"ReID候选{name}存在无法解码的评价图片")
        records.append(
            {
                "name": name,
                "evaluation_summary": str(summary_path),
                "training_summary": str(training_summary_path.resolve()),
                "manifest": str(manifest),
                "checkpoint": str(checkpoint),
                "class_names": [str(value) for value in class_names],
                "image_count": int(summary.get("image_count", 0)),
                "metrics": metrics,
                "training_hyperparameters": hyperparameters,
                "evaluation_outputs": [str(path.resolve()) for path in outputs],
            }
        )
    if not records:
        raise ValueError("至少需要一个ReID valid候选")
    if len(manifests) != 1:
        raise RuntimeError(f"ReID候选没有使用同一个valid manifest: {sorted(manifests)}")
    if len(class_orders) != 1:
        raise RuntimeError("ReID候选的身份类别顺序不一致")
    if any(record["image_count"] < 1 for record in records):
        raise RuntimeError("ReID候选存在空valid评价")

    ranked = sorted(
        records,
        key=lambda item: (
            item["metrics"]["macro_top1_accuracy"],
            item["metrics"]["top1_accuracy"],
            item["metrics"]["top3_accuracy"],
        ),
        reverse=True,
    )
    selected = ranked[0]
    measured = selected["metrics"]["macro_top1_accuracy"]
    return {
        "success": True,
        "quality_passed": measured >= threshold,
        "selection_split": "val",
        "selection_metric": "macro_top1_accuracy",
        "minimum_macro_top1": threshold,
        "test_used_for_selection": False,
        "shared_manifest": next(iter(manifests)),
        "class_names": list(next(iter(class_orders))),
        "selected_name": selected["name"],
        "selected_checkpoint": selected["checkpoint"],
        "selected_metrics": selected["metrics"],
        "selected_hyperparameters": selected["training_hyperparameters"],
        "candidates": ranked,
    }
