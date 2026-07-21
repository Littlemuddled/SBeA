#!/usr/bin/env python3
"""DLC内部选模和候选/作者比较的纯CPU测试。"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.evaluation.dlc_selection import (
    compare_dlc_holdout_evaluations,
    select_dlc_snapshot,
)


def _snapshot(root: Path, iteration: int) -> None:
    prefix = root / f"snapshot-{iteration}"
    Path(str(prefix) + ".index").write_bytes(b"index")
    Path(str(prefix) + ".data-00000-of-00001").write_bytes(b"data")
    Path(str(prefix) + ".meta").write_bytes(b"meta")


def _holdout(path: Path, error: float) -> None:
    payload = {
        "evaluation_completed": True,
        "metric_scope": "published_prediction_reference_regression_not_manual_ground_truth",
        "label_h5_sha256": "same",
        "metrics": {
            "image_count": 10,
            "keypoint_count": 2,
            "valid_label_count": 19,
            "mean_error_px": error,
            "median_error_px": error * 0.8,
            "p90_error_px": error * 1.8,
            "pck_10px": 0.7,
            "pcutoff_coverage": 0.9,
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def main() -> int:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        project = root / "project"
        train = project / "dlc-models" / "iteration-0" / "model" / "train"
        train.mkdir(parents=True)
        (train / "pose_cfg.yaml").write_text("num_joints: 2\n", encoding="utf-8")
        for iteration in (50000, 100000, 150000):
            _snapshot(train, iteration)
        config = project / "config.yaml"
        config.write_text(yaml.safe_dump({"snapshotindex": -1}), encoding="utf-8")
        evaluation = root / "evaluation.json"
        evaluation_payload = {
            "success": True,
            "evaluation_method": "deeplabcut.evaluate_network",
            "config": str(config),
            "evaluated_snapshot_count": 3,
            "all_metrics": [
                {"Training iterations:": 50000.0, "Test error(px)": 12.0},
                {"Training iterations:": 100000.0, "Test error(px)": 7.0},
                {"Training iterations:": 150000.0, "Test error(px)": 8.0},
            ],
        }
        evaluation.write_text(
            json.dumps(evaluation_payload),
            encoding="utf-8",
        )
        selected = select_dlc_snapshot(
            evaluation_summary=evaluation,
            config=config,
            output_root=root / "selection",
            update_config=True,
        )
        assert selected["selected_iteration"] == 100000
        assert selected["selected_snapshot_index"] == 1
        assert yaml.safe_load(config.read_text())["snapshotindex"] == 1
        assert cv2.imread(str(root / "selection" / "dlc_snapshot_selection.png")) is not None

        # 不成功、来源错误或数量不一致的旧评价JSON均不得参与正式选模。
        for key, value in (
            ("success", False),
            ("evaluation_method", "other"),
            ("config", str(root / "other.yaml")),
            ("evaluated_snapshot_count", 2),
        ):
            invalid = dict(evaluation_payload)
            invalid[key] = value
            evaluation.write_text(json.dumps(invalid), encoding="utf-8")
            try:
                select_dlc_snapshot(
                    evaluation_summary=evaluation,
                    config=config,
                    output_root=root / f"invalid-{key}",
                )
            except RuntimeError:
                pass
            else:
                raise AssertionError(f"DLC无效评价字段没有被拒绝: {key}")
        evaluation.write_text(json.dumps(evaluation_payload), encoding="utf-8")

        candidate, author = root / "candidate.json", root / "author.json"
        _holdout(candidate, 6.0)
        _holdout(author, 8.0)
        compared = compare_dlc_holdout_evaluations(
            candidate_summary=candidate,
            author_summary=author,
            output_root=root / "comparison",
        )
        assert compared["success"] is True
        assert compared["quality_passed"] is True
        assert compared["candidate_to_author_mean_error_ratio"] == 0.75
        assert compared["paper_reference_comparable"] is False
        assert cv2.imread(str(root / "comparison" / "dlc_holdout_comparison.png")) is not None
    print("dlc_checkpoint_selection_test=passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
