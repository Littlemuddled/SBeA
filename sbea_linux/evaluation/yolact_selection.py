"""YOLACT checkpoint 的 valid-only 排名和作者基线质量门禁。

本模块故意不导入 PyTorch：训练仍在 GPU 上运行时，可以先用纯 Python 单元测试验证
选模规则。真正模型推理由 ``scripts/select_yolact_checkpoint.py`` 逐 checkpoint 启动，
这里仅处理已经落盘的评价摘要，确保 test 指标永远不会参与 checkpoint 选择。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable


# 排名首先看 COCO 主指标，其次看实例几何；AP50 只作为最后的稳定 tie-breaker。
RANKING_KEYS = ("AP_50_95", "mask_iou_mean", "AP_50", "mask_recall_iou_50")
# 质量门禁同时约束严格 AP、宽松 AP 和几何 IoU，避免某个单一指标偶然变好。
GATE_KEYS = ("AP_50_95", "AP_50", "mask_iou_mean", "mask_recall_iou_50")


def extract_yolact_metrics(summary: dict[str, Any]) -> dict[str, float]:
    """从独立评价摘要读取有限指标；缺字段或 NaN 直接失败而不是填零。"""

    if summary.get("success") is not True:
        raise ValueError("YOLACT evaluation summary does not declare success=true")
    coco = summary.get("coco_segmentation")
    matching = summary.get("hungarian_mask_iou")
    if not isinstance(coco, dict) or not isinstance(matching, dict):
        raise ValueError("YOLACT evaluation summary is missing metric groups")
    values = {
        "AP_50_95": coco.get("AP_50_95"),
        "AP_50": coco.get("AP_50"),
        "AP_75": coco.get("AP_75"),
        "mask_iou_mean": matching.get("mean"),
        "mask_iou_median": matching.get("median"),
        "mask_recall_iou_50": matching.get("recall_iou_50"),
        "mask_recall_iou_75": matching.get("recall_iou_75"),
    }
    parsed: dict[str, float] = {}
    for name, value in values.items():
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"YOLACT metric {name} is missing or non-finite: {value!r}")
        parsed[name] = float(value)
    return parsed


def _rank_tuple(record: dict[str, Any]) -> tuple[float, ...]:
    metrics = record["metrics"]
    return tuple(float(metrics[key]) for key in RANKING_KEYS)


def build_valid_selection_report(
    *,
    candidate_records: Iterable[dict[str, Any]],
    author_summary: dict[str, Any],
    required_fraction: float = 1.0,
) -> dict[str, Any]:
    """只根据 valid 结果选择候选，并判断是否达到作者同协议基线。

    ``candidate_records`` 可以包含评价失败项。失败项会保留在报告中用于诊断，但绝不
    进入排名；这样既不会吞掉某个 checkpoint 的错误，也允许后续 checkpoint 继续评价。
    """

    if not 0 < required_fraction <= 1.5:
        raise ValueError("required_fraction must be in (0, 1.5]")
    author_metrics = extract_yolact_metrics(author_summary)
    records = [dict(record) for record in candidate_records]
    successful: list[dict[str, Any]] = []
    for record in records:
        if record.get("evaluation_success") is not True:
            continue
        metrics = record.get("metrics")
        if not isinstance(metrics, dict):
            raise ValueError("Successful candidate is missing parsed metrics")
        for key in RANKING_KEYS:
            value = metrics.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"Candidate metric {key} is missing or non-finite")
        successful.append(record)

    selected = max(successful, key=_rank_tuple) if successful else None
    gate_details: dict[str, Any] = {}
    quality_passed = False
    if selected is not None:
        for key in GATE_KEYS:
            reference = author_metrics[key]
            required = reference * required_fraction
            actual = float(selected["metrics"][key])
            gate_details[key] = {
                "actual": actual,
                "author_reference": reference,
                "required_fraction": required_fraction,
                "required_minimum": required,
                "passed": actual >= required,
            }
        quality_passed = all(item["passed"] for item in gate_details.values())

    return {
        "success": bool(selected is not None),
        "quality_passed": quality_passed,
        "selection_split": "valid",
        "test_used_for_selection": False,
        "ranking_keys": list(RANKING_KEYS),
        "gate_keys": list(GATE_KEYS),
        "required_fraction": required_fraction,
        "author_valid_metrics": author_metrics,
        "candidate_count": len(records),
        "successful_evaluation_count": len(successful),
        "failed_evaluation_count": len(records) - len(successful),
        "selected_checkpoint": selected.get("checkpoint") if selected else None,
        "selected_iteration": selected.get("iteration") if selected else None,
        "selected_valid_metrics": selected.get("metrics") if selected else None,
        "quality_gate": gate_details,
        "candidates": records,
    }


def checkpoint_iteration(path: Path) -> int:
    """解析正式命名的迭代 checkpoint，拒绝含糊文件名。"""

    prefix = "checkpoint_iteration_"
    if not path.name.startswith(prefix) or path.suffix != ".pth":
        raise ValueError(f"Not an iteration checkpoint: {path}")
    value = path.stem[len(prefix) :]
    if not value.isdigit() or int(value) < 1:
        raise ValueError(f"Invalid checkpoint iteration: {path}")
    return int(value)

