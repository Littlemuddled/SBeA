#!/usr/bin/env python3
"""YOLACT valid-only checkpoint选优的纯Python正负回归。"""

from __future__ import annotations

import tempfile
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.evaluation.yolact_selection import (
    build_valid_selection_report,
    checkpoint_iteration,
    extract_yolact_metrics,
)


def summary(ap: float, ap50: float, iou: float, recall: float) -> dict:
    return {
        "success": True,
        "coco_segmentation": {"AP_50_95": ap, "AP_50": ap50, "AP_75": ap * 0.8},
        "hungarian_mask_iou": {
            "mean": iou,
            "median": iou,
            "recall_iou_50": recall,
            "recall_iou_75": recall * 0.5,
        },
    }


def candidate(iteration: int, values: dict, success: bool = True) -> dict:
    return {
        "iteration": iteration,
        "checkpoint": f"checkpoint_iteration_{iteration:06d}.pth",
        "evaluation_success": success,
        "metrics": extract_yolact_metrics(values) if success else None,
        "run": {"return_code": 0 if success else 1},
    }


def main() -> int:
    author = summary(0.28, 0.67, 0.53, 0.55)
    weak = candidate(10_000, summary(0.20, 0.72, 0.54, 0.56))
    strong = candidate(20_000, summary(0.30, 0.69, 0.56, 0.59))
    failed = candidate(30_000, summary(0, 0, 0, 0), success=False)
    passed = build_valid_selection_report(
        candidate_records=[weak, strong, failed], author_summary=author
    )
    assert passed["selected_iteration"] == 20_000
    assert passed["quality_passed"] is True
    assert passed["failed_evaluation_count"] == 1
    assert passed["test_used_for_selection"] is False

    # AP50单项较高不能掩盖主AP不足；排名和门禁都只能看valid记录。
    only_weak = build_valid_selection_report(
        candidate_records=[weak], author_summary=author
    )
    assert only_weak["selected_iteration"] == 10_000
    assert only_weak["quality_passed"] is False
    assert only_weak["quality_gate"]["AP_50_95"]["passed"] is False

    no_success = build_valid_selection_report(
        candidate_records=[failed], author_summary=author
    )
    assert no_success["success"] is False
    assert no_success["selected_checkpoint"] is None
    assert no_success["quality_passed"] is False

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "checkpoint_iteration_010000.pth"
        assert checkpoint_iteration(path) == 10_000
    try:
        checkpoint_iteration(Path("last_training_checkpoint.pth"))
    except ValueError:
        pass
    else:
        raise AssertionError("含糊last checkpoint文件名不应参与正式选优")
    print("YOLACT_CHECKPOINT_SELECTION_TEST_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
