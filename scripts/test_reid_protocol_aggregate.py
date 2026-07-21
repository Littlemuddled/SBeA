#!/usr/bin/env python3
"""ReID多协议聚合的ImageNet初始化、指标和可视化契约回归。"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.evaluation.reid_protocols import (
    build_reid_protocol_report,
    validate_reid_protocol_result,
)


def make_result(root: Path, score: float, initialization: str) -> None:
    evaluation = root / "evaluation"
    evaluation.mkdir(parents=True)
    (root / "best_model_state.pt").write_bytes(b"weights")
    manifest = root / "manifest.csv"
    manifest.write_text("path,label,split\n", encoding="utf-8")
    image = np.full((80, 120, 3), 160, dtype=np.uint8)
    for name in ("reid_confusion_matrix.png", "reid_errors_or_samples.jpg"):
        assert cv2.imwrite(str(evaluation / name), image)
    (evaluation / "validation_predictions.csv").write_text("a,b\n", encoding="utf-8")
    (root / "training_summary.json").write_text(json.dumps({
        "success": True,
        "manifest": str(manifest),
        "root_initialization_mode": initialization,
        "epochs": 20,
        "elapsed_seconds": 12.0,
        "best_val_accuracy": score,
    }), encoding="utf-8")
    (evaluation / "evaluation_summary.json").write_text(json.dumps({
        "success": True,
        "checkpoint": str(root / "best_model_state.pt"),
        "manifest": str(manifest),
        "split_policy": "synthetic temporal protocol",
        "class_names": ["A1", "A2"],
        "image_count": 20,
        "top1_accuracy": score,
        "top3_accuracy": 1.0,
        "mean_confidence": 0.9,
        "per_class": {
            "A1": {"correct": 9, "count": 10, "accuracy": score},
            "A2": {"correct": 9, "count": 10, "accuracy": score},
        },
        "output_files": [
            "validation_predictions.csv", "reid_confusion_matrix.png",
            "reid_errors_or_samples.jpg",
        ],
    }), encoding="utf-8")


def main() -> int:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        make_result(root / "p1", 0.90, "imagenet_backbone_random_identity_head")
        make_result(root / "p2", 0.70, "imagenet_backbone_random_identity_head")
        first = validate_reid_protocol_result("p1", root / "p1")
        second = validate_reid_protocol_result("p2", root / "p2")
        report = build_reid_protocol_report([first, second])
        assert report["success"] is True
        assert report["all_protocols_meet_paper_single_image_reference"] is False
        assert first["metrics"]["macro_top1_accuracy"] == 0.9

        make_result(root / "bad", 0.99, "random_all_parameters")
        try:
            validate_reid_protocol_result("bad", root / "bad")
        except RuntimeError:
            pass
        else:
            raise AssertionError("全参数随机初始化不应冒充正式ImageNet协议")
    print("REID_PROTOCOL_AGGREGATE_TEST_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
