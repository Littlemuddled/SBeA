"""ReID修复模型的跨会话最终质量审计。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def _read_json(path: Path, description: str) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"{description}缺失或为空: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"{description}根节点不是JSON对象: {path}")
    return value


def _evaluation_metrics(summary: dict[str, Any], description: str) -> dict[str, float]:
    if summary.get("success") is not True:
        raise RuntimeError(f"{description}没有声明成功")
    class_names = summary.get("class_names")
    per_class = summary.get("per_class")
    if not isinstance(class_names, list) or not class_names:
        raise RuntimeError(f"{description}缺少身份类别")
    if not isinstance(per_class, dict) or set(per_class) != set(class_names):
        raise RuntimeError(f"{description}逐身份结果不完整")
    class_accuracy = [float(per_class[name]["accuracy"]) for name in class_names]
    metrics = {
        "top1_accuracy": float(summary.get("top1_accuracy", math.nan)),
        "macro_top1_accuracy": sum(class_accuracy) / len(class_accuracy),
        "top3_accuracy": float(summary.get("top3_accuracy", math.nan)),
        "mean_confidence": float(summary.get("mean_confidence", math.nan)),
    }
    if any(not math.isfinite(value) for value in [*metrics.values(), *class_accuracy]):
        raise RuntimeError(f"{description}含NaN或无穷指标")
    return metrics


def build_reid_repair_final_report(
    *,
    selection_report_path: Path,
    candidate_summary_path: Path,
    author_summary_path: Path,
    expected_manifest: Path,
    minimum_author_fraction: float = 1.0,
) -> dict[str, Any]:
    """组合内部valid选模证据与一次性跨会话评价，形成最终ReID门禁。"""

    if not 0 < minimum_author_fraction <= 1:
        raise ValueError("minimum_author_fraction必须在(0, 1]内")
    selection = _read_json(selection_report_path, "ReID内部选模报告")
    candidate = _read_json(candidate_summary_path, "ReID跨会话候选评价")
    author = _read_json(author_summary_path, "ReID跨会话作者控制")
    if selection.get("success") is not True:
        raise RuntimeError("ReID内部选模报告本身无效")
    if selection.get("test_used_for_selection") is not False:
        raise RuntimeError("ReID选模报告不能证明外部测试未参与选模")
    if selection.get("cross_session_used_for_selection") is not False:
        raise RuntimeError("跨会话数据参与了ReID选模，拒绝最终评价")

    expected_checkpoint = Path(selection["selected_checkpoint"]).resolve()
    if Path(candidate.get("checkpoint", "")).resolve() != expected_checkpoint:
        raise RuntimeError("跨会话评价没有使用valid-only选中的ReID checkpoint")
    resolved_manifest = expected_manifest.resolve()
    for description, summary in (("候选", candidate), ("作者", author)):
        if Path(summary.get("manifest", "")).resolve() != resolved_manifest:
            raise RuntimeError(f"{description}跨会话评价manifest与约定不一致")
    if candidate.get("class_names") != author.get("class_names"):
        raise RuntimeError("候选与作者控制的身份类别顺序不一致")
    if int(candidate.get("image_count", -1)) != int(author.get("image_count", -2)):
        raise RuntimeError("候选与作者控制的跨会话样本数不一致")

    candidate_metrics = _evaluation_metrics(candidate, "ReID跨会话候选评价")
    author_metrics = _evaluation_metrics(author, "ReID跨会话作者控制")
    checks: list[dict[str, Any]] = [
        {
            "name": "internal_temporal_validation_gate",
            "passed": selection.get("quality_passed") is True,
            "selection_report": str(selection_report_path.resolve()),
        }
    ]
    for metric in ("macro_top1_accuracy", "top1_accuracy", "top3_accuracy"):
        required = author_metrics[metric] * minimum_author_fraction
        checks.append(
            {
                "name": f"cross_session_{metric}_vs_author",
                "measured": candidate_metrics[metric],
                "reference": author_metrics[metric],
                "required_fraction": minimum_author_fraction,
                "required_value": required,
                "passed": candidate_metrics[metric] >= required,
            }
        )
    quality_passed = all(check["passed"] for check in checks)
    return {
        "success": True,
        "quality_passed": quality_passed,
        "selection_report": str(selection_report_path.resolve()),
        "candidate_summary": str(candidate_summary_path.resolve()),
        "author_summary": str(author_summary_path.resolve()),
        "selected_variant": selection["selected_name"],
        "selected_checkpoint": str(expected_checkpoint),
        "selected_hyperparameters": selection["selected_hyperparameters"],
        "selection_quality_passed": selection.get("quality_passed") is True,
        "cross_session_used_for_selection": False,
        "cross_session_manifest": str(resolved_manifest),
        "cross_session_image_count": int(candidate["image_count"]),
        "candidate_metrics": candidate_metrics,
        "author_metrics": author_metrics,
        "minimum_author_fraction": minimum_author_fraction,
        "checks": checks,
    }
