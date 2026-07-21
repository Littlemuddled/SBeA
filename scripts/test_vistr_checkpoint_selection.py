#!/usr/bin/env python3
"""VisTR valid-only选优的正负和协议隔离回归。"""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.evaluation.vistr_selection import (
    build_vistr_selection_report,
    extract_vistr_metrics,
    vistr_checkpoint_epoch,
)


def summary(iou: float, dice: float, recall: float, area: float, empty: int) -> dict:
    return {
        "success": True,
        "split": "valid",
        "dataset_root": "/data",
        "annotation": "/data/valid.json",
        "frame_count": 100,
        "target_instance_count": 200,
        "mean_matched_iou": iou,
        "mean_matched_dice": dice,
        "recall_iou50": recall,
        "recall_iou75": recall * 0.5,
        "matched_area_ratio": {"median": area},
        "empty_prediction_count": empty,
        "confidence_saturation_rate_ge_0_99": 1.0,
    }


def record(epoch: int, value: dict, success: bool = True) -> dict:
    return {
        "epoch": epoch,
        "checkpoint": f"checkpoint_epoch_{epoch:04d}.pth",
        "evaluation_success": success,
        "metrics": extract_vistr_metrics(value, require_valid=True) if success else None,
        "protocol": {
            key: value[key]
            for key in ("dataset_root", "annotation", "frame_count", "target_instance_count")
        } if success else None,
    }


def main() -> int:
    author = summary(0.55, 0.67, 0.79, 1.19, 8)
    weak = record(1, summary(0.50, 0.70, 0.80, 1.19, 4))
    strong = record(2, summary(0.57, 0.71, 0.82, 1.25, 7))
    failed = record(3, summary(0, 0, 0, 1, 100), success=False)
    report = build_vistr_selection_report(
        candidate_records=[weak, strong, failed], author_summary=author
    )
    assert report["selected_epoch"] == 2
    assert report["quality_passed"] is True
    assert report["test_used_for_selection"] is False
    weak_report = build_vistr_selection_report(
        candidate_records=[weak], author_summary=author
    )
    assert weak_report["quality_passed"] is False
    assert weak_report["quality_gate"][0]["name"] == "mean_matched_iou"
    assert weak_report["quality_gate"][0]["passed"] is False
    assert vistr_checkpoint_epoch(Path("checkpoint_epoch_0014.pth")) == 14
    try:
        vistr_checkpoint_epoch(Path("checkpoint.pth"))
    except ValueError:
        pass
    else:
        raise AssertionError("VisTR latest别名不应参与正式epoch选优")

    mismatched = record(4, summary(0.9, 0.9, 0.9, 1.2, 0))
    mismatched["protocol"]["frame_count"] = 99
    try:
        build_vistr_selection_report(
            candidate_records=[mismatched], author_summary=author
        )
    except ValueError:
        pass
    else:
        raise AssertionError("不同协议不应进入VisTR排名")
    print("VISTR_CHECKPOINT_SELECTION_TEST_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
