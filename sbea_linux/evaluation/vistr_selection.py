"""VisTR epoch checkpoint 的 valid-only选优与作者参考门禁。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable


RANKING_KEYS = ("mean_matched_iou", "mean_matched_dice", "recall_iou50")


def extract_vistr_metrics(summary: dict[str, Any], *, require_valid: bool) -> dict[str, float]:
    if summary.get("success") is not True:
        raise ValueError("VisTR evaluation does not declare success=true")
    if require_valid and summary.get("split") != "valid":
        raise ValueError("VisTR checkpoint selection accepts valid summaries only")
    area = summary.get("matched_area_ratio")
    if not isinstance(area, dict):
        raise ValueError("VisTR evaluation lacks matched_area_ratio")
    values = {
        "mean_matched_iou": summary.get("mean_matched_iou"),
        "mean_matched_dice": summary.get("mean_matched_dice"),
        "recall_iou50": summary.get("recall_iou50"),
        "recall_iou75": summary.get("recall_iou75"),
        "matched_area_ratio_median": area.get("median"),
        "empty_prediction_count": summary.get("empty_prediction_count"),
        "confidence_saturation_rate_ge_0_99": summary.get(
            "confidence_saturation_rate_ge_0_99"
        ),
    }
    parsed = {}
    for key, value in values.items():
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"VisTR metric {key} is missing or non-finite: {value!r}")
        parsed[key] = float(value)
    if parsed["empty_prediction_count"] < 0:
        raise ValueError("VisTR empty_prediction_count must be non-negative")
    return parsed


def vistr_checkpoint_epoch(path: Path) -> int:
    prefix = "checkpoint_epoch_"
    if not path.name.startswith(prefix) or path.suffix != ".pth":
        raise ValueError(f"Not a named VisTR epoch checkpoint: {path}")
    text = path.stem[len(prefix) :]
    if not text.isdigit() or int(text) < 1:
        raise ValueError(f"Invalid VisTR epoch checkpoint: {path}")
    return int(text)


def _protocol(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        key: summary.get(key)
        for key in ("dataset_root", "annotation", "frame_count", "target_instance_count")
    }


def build_vistr_selection_report(
    *,
    candidate_records: Iterable[dict[str, Any]],
    author_summary: dict[str, Any],
    minimum_reference_fraction: float = 1.0,
    maximum_area_median_relative_deviation: float = 0.2,
) -> dict[str, Any]:
    if not 0 < minimum_reference_fraction <= 1.5:
        raise ValueError("minimum_reference_fraction must be in (0,1.5]")
    if not 0 <= maximum_area_median_relative_deviation < 1:
        raise ValueError("maximum area deviation must be in [0,1)")
    author_metrics = extract_vistr_metrics(author_summary, require_valid=True)
    author_protocol = _protocol(author_summary)
    records = [dict(record) for record in candidate_records]
    successful = []
    for record in records:
        if record.get("evaluation_success") is not True:
            continue
        if record.get("protocol") != author_protocol:
            raise ValueError("Candidate VisTR evaluation protocol differs from author reference")
        metrics = record.get("metrics")
        if not isinstance(metrics, dict):
            raise ValueError("Successful VisTR candidate lacks metrics")
        successful.append(record)
    selected = max(
        successful,
        key=lambda item: tuple(float(item["metrics"][key]) for key in RANKING_KEYS),
        default=None,
    )
    checks = []
    if selected is not None:
        for key in RANKING_KEYS:
            measured = float(selected["metrics"][key])
            reference = author_metrics[key]
            threshold = reference * minimum_reference_fraction
            checks.append({
                "name": key, "measured": measured, "reference": reference,
                "threshold": threshold, "passed": measured >= threshold,
            })
        measured_area = float(selected["metrics"]["matched_area_ratio_median"])
        reference_area = author_metrics["matched_area_ratio_median"]
        deviation = abs(measured_area / reference_area - 1.0)
        checks.append({
            "name": "matched_area_ratio_median_relative_deviation",
            "measured": deviation,
            "candidate_area_ratio_median": measured_area,
            "reference_area_ratio_median": reference_area,
            "threshold": maximum_area_median_relative_deviation,
            "passed": deviation <= maximum_area_median_relative_deviation,
        })
        measured_empty = int(selected["metrics"]["empty_prediction_count"])
        reference_empty = int(author_metrics["empty_prediction_count"])
        checks.append({
            "name": "empty_prediction_count", "measured": measured_empty,
            "reference": reference_empty, "threshold": reference_empty,
            "passed": measured_empty <= reference_empty,
        })
    quality_passed = bool(checks) and all(check["passed"] for check in checks)
    return {
        "success": selected is not None,
        "quality_passed": quality_passed,
        "selection_split": "valid",
        "test_used_for_selection": False,
        "ranking_keys": list(RANKING_KEYS),
        "author_valid_metrics": author_metrics,
        "author_protocol": author_protocol,
        "minimum_reference_fraction": minimum_reference_fraction,
        "maximum_area_median_relative_deviation": maximum_area_median_relative_deviation,
        "candidate_count": len(records),
        "successful_evaluation_count": len(successful),
        "failed_evaluation_count": len(records) - len(successful),
        "selected_checkpoint": selected.get("checkpoint") if selected else None,
        "selected_epoch": selected.get("epoch") if selected else None,
        "selected_valid_metrics": selected.get("metrics") if selected else None,
        "quality_gate": checks,
        "confidence_note": "confidence saturation is diagnostic only and never enters ranking",
        "candidates": records,
    }


def compare_vistr_external_test(
    *,
    candidate_summary: dict[str, Any],
    author_summary: dict[str, Any],
    minimum_reference_fraction: float = 1.0,
    maximum_area_median_relative_deviation: float = 0.2,
) -> dict[str, Any]:
    """在同一个外部test集上比较valid选出的候选模型与作者模型。

    这个函数不负责选checkpoint，只接受已经完成选模的模型输出。这样可以从
    数据契约上阻止test指标反向参与epoch或超参数选择。
    """

    if not 0 < minimum_reference_fraction <= 1.5:
        raise ValueError("minimum_reference_fraction must be in (0,1.5]")
    if not 0 <= maximum_area_median_relative_deviation < 1:
        raise ValueError("maximum area deviation must be in [0,1)")
    if candidate_summary.get("split") != "test":
        raise ValueError("Candidate VisTR external evaluation must use split=test")
    if author_summary.get("split") != "test":
        raise ValueError("Author VisTR external evaluation must use split=test")
    candidate_protocol = _protocol(candidate_summary)
    author_protocol = _protocol(author_summary)
    if candidate_protocol != author_protocol:
        raise ValueError("Candidate and author VisTR external protocols differ")

    candidate = extract_vistr_metrics(candidate_summary, require_valid=False)
    author = extract_vistr_metrics(author_summary, require_valid=False)
    checks: list[dict[str, Any]] = []
    for key in RANKING_KEYS:
        measured = candidate[key]
        reference = author[key]
        threshold = reference * minimum_reference_fraction
        checks.append(
            {
                "name": key,
                "measured": measured,
                "reference": reference,
                "threshold": threshold,
                "passed": measured >= threshold,
            }
        )

    measured_area = candidate["matched_area_ratio_median"]
    reference_area = author["matched_area_ratio_median"]
    if reference_area <= 0:
        raise ValueError("Author matched area ratio must be positive")
    area_deviation = abs(measured_area / reference_area - 1.0)
    checks.append(
        {
            "name": "matched_area_ratio_median_relative_deviation",
            "measured": area_deviation,
            "candidate_area_ratio_median": measured_area,
            "reference_area_ratio_median": reference_area,
            "threshold": maximum_area_median_relative_deviation,
            "passed": area_deviation <= maximum_area_median_relative_deviation,
        }
    )
    measured_empty = int(candidate["empty_prediction_count"])
    reference_empty = int(author["empty_prediction_count"])
    checks.append(
        {
            "name": "empty_prediction_count",
            "measured": measured_empty,
            "reference": reference_empty,
            "threshold": reference_empty,
            "passed": measured_empty <= reference_empty,
        }
    )
    return {
        "success": True,
        "quality_passed": all(check["passed"] for check in checks),
        "evaluation_split": "test",
        "test_used_for_selection": False,
        "external_test_performed_after_valid_selection": True,
        "protocol": candidate_protocol,
        "candidate_metrics": candidate,
        "author_metrics": author,
        "minimum_reference_fraction": minimum_reference_fraction,
        "maximum_area_median_relative_deviation": (
            maximum_area_median_relative_deviation
        ),
        "quality_gate": checks,
    }


def attach_vistr_external_test_results(
    report: dict[str, Any],
    *,
    candidate_summary: dict[str, Any] | None,
    author_summary: dict[str, Any] | None,
    candidate_run: dict[str, Any],
    author_run: dict[str, Any],
    minimum_reference_fraction: float = 1.0,
    maximum_area_median_relative_deviation: float = 0.2,
) -> dict[str, Any]:
    """把一次性test结果写回valid选模报告，并显式保存失败原因。

    test失败不能抹掉已经完成的valid选模证据，但也绝不能被解释为质量通过。
    因此该函数始终保留两侧运行记录，并让调用方以非零状态结束。
    """

    report["test_evaluation_attempted"] = True
    report["test_evaluation_performed"] = False
    report["test_comparison"] = None
    report["test_runs"] = {
        "selected_candidate": candidate_run,
        "author_reference": author_run,
    }
    failed_roles = []
    if candidate_summary is None:
        failed_roles.append("selected_candidate")
    if author_summary is None:
        failed_roles.append("author_reference")
    if failed_roles:
        report["test_failure"] = {
            "kind": "evaluation_failed",
            "failed_roles": failed_roles,
            "message": "VisTR valid通过后的test评价失败",
        }
        report["quality_passed"] = False
        return report

    try:
        comparison = compare_vistr_external_test(
            candidate_summary=candidate_summary,
            author_summary=author_summary,
            minimum_reference_fraction=minimum_reference_fraction,
            maximum_area_median_relative_deviation=(
                maximum_area_median_relative_deviation
            ),
        )
    except ValueError as error:
        report["test_failure"] = {
            "kind": "comparison_contract_failed",
            "failed_roles": [],
            "exception_type": type(error).__name__,
            "message": str(error),
        }
        report["quality_passed"] = False
        return report

    comparison.update(
        {"candidate_run": candidate_run, "author_run": author_run}
    )
    report["test_evaluation_performed"] = True
    report["test_comparison"] = comparison
    report["test_failure"] = None
    return report


def vistr_selection_and_test_quality_passed(
    report: dict[str, Any], *, test_required: bool
) -> bool:
    """组合valid选模和一次性test门禁，防止“跑过test”被误当作“通过test”。"""

    valid_passed = report.get(
        "valid_quality_passed", report.get("quality_passed")
    ) is True
    if not valid_passed:
        return False
    if not test_required:
        return True
    comparison = report.get("test_comparison")
    return bool(
        report.get("test_evaluation_performed") is True
        and isinstance(comparison, dict)
        and comparison.get("success") is True
        and comparison.get("quality_passed") is True
        and comparison.get("test_used_for_selection") is False
        and comparison.get("external_test_performed_after_valid_selection") is True
    )
