#!/usr/bin/env python3
"""回归VisTR外部test门禁、协议隔离和可视化。"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2

from compare_vistr_external_test import main as compare_main
from select_vistr_checkpoint import write_test_chart
from sbea_linux.evaluation.vistr_selection import (
    attach_vistr_external_test_results,
    compare_vistr_external_test,
    vistr_selection_and_test_quality_passed,
)


def summary(*, split: str = "test", iou: float = 0.8) -> dict:
    return {
        "success": True,
        "split": split,
        "dataset_root": "/external/data",
        "annotation": "/external/data/annotations/instances_test_sub.json",
        "frame_count": 100,
        "target_instance_count": 200,
        "mean_matched_iou": iou,
        "mean_matched_dice": 0.85,
        "recall_iou50": 0.9,
        "recall_iou75": 0.7,
        "matched_area_ratio": {"median": 1.0},
        "empty_prediction_count": 1,
        "confidence_saturation_rate_ge_0_99": 0.5,
    }


def main() -> int:
    author = summary(iou=0.75)
    candidate = summary(iou=0.8)
    passed = compare_vistr_external_test(
        candidate_summary=candidate, author_summary=author
    )
    assert passed["quality_passed"] is True
    assert passed["test_used_for_selection"] is False

    failed_candidate = summary(iou=0.7)
    failed = compare_vistr_external_test(
        candidate_summary=failed_candidate, author_summary=author
    )
    assert failed["quality_passed"] is False
    base_report = {
        "quality_passed": True,
        "valid_quality_passed": True,
        "test_evaluation_performed": True,
        "test_comparison": passed,
    }
    assert vistr_selection_and_test_quality_passed(
        base_report, test_required=True
    ) is True
    base_report["test_comparison"] = failed
    assert vistr_selection_and_test_quality_passed(
        base_report, test_required=True
    ) is False
    assert vistr_selection_and_test_quality_passed(
        {"valid_quality_passed": False}, test_required=False
    ) is False

    # 作者test读取失败时仍要保留valid选模报告和两侧运行记录，但质量必须失败。
    partial_report = {
        "quality_passed": True,
        "valid_quality_passed": True,
    }
    attach_vistr_external_test_results(
        partial_report,
        candidate_summary=candidate,
        author_summary=None,
        candidate_run={"return_code": 0, "log": "candidate.log"},
        author_run={"return_code": 1, "log": "author.log"},
    )
    assert partial_report["test_evaluation_attempted"] is True
    assert partial_report["test_evaluation_performed"] is False
    assert partial_report["quality_passed"] is False
    assert partial_report["test_failure"]["failed_roles"] == ["author_reference"]
    assert partial_report["test_runs"]["selected_candidate"]["return_code"] == 0
    assert vistr_selection_and_test_quality_passed(
        partial_report, test_required=True
    ) is False
    mismatched = summary(iou=0.8)
    mismatched["frame_count"] = 99
    try:
        compare_vistr_external_test(
            candidate_summary=mismatched, author_summary=author
        )
    except ValueError:
        pass
    else:
        raise AssertionError("外部test门禁接受了不同评价协议")
    try:
        compare_vistr_external_test(
            candidate_summary=summary(split="valid"), author_summary=author
        )
    except ValueError:
        pass
    else:
        raise AssertionError("外部test门禁接受了valid摘要")

    with tempfile.TemporaryDirectory(prefix="sbea-vistr-external-") as temporary:
        root = Path(temporary)
        candidate_path = root / "candidate.json"
        author_path = root / "author.json"
        selection_path = root / "selection.json"
        candidate_path.write_text(json.dumps(candidate), encoding="utf-8")
        author_path.write_text(json.dumps(author), encoding="utf-8")
        selection_path.write_text(
            json.dumps(
                {
                    "quality_passed": True,
                    "selection_split": "valid",
                    "test_used_for_selection": False,
                }
            ),
            encoding="utf-8",
        )
        import sys

        original = sys.argv
        sys.argv = [
            "compare_vistr_external_test.py",
            "--candidate-summary",
            str(candidate_path),
            "--author-summary",
            str(author_path),
            "--selection-report",
            str(selection_path),
            "--output-root",
            str(root / "output"),
        ]
        try:
            assert compare_main() == 0
        finally:
            sys.argv = original
        chart = root / "output" / "vistr_external_test_comparison.png"
        assert cv2.imread(str(chart), cv2.IMREAD_COLOR) is not None
        integrated_chart = root / "vistr_test_comparison.png"
        write_test_chart({"test_comparison": passed}, integrated_chart)
        assert cv2.imread(str(integrated_chart), cv2.IMREAD_COLOR) is not None
    print("VISTR_EXTERNAL_TEST_OK pass=1 fail=1 protocol=1 split=1 visual=1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
