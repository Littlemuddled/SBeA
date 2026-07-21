#!/usr/bin/env python3
"""ReID修复选模的合成协议回归测试。"""

from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from sbea_linux.evaluation.reid_selection import build_reid_repair_selection_report


def _make_variant(root: Path, manifest: Path, score: float) -> None:
    evaluation = root / "evaluation"
    evaluation.mkdir(parents=True)
    (root / "best_model_state.pt").write_bytes(b"synthetic-weights")
    training_hyperparameters = {
        "batch_size": 8,
        "workers": 0,
        "learning_rate": 1e-3,
        "backbone_learning_rate": None,
        "weight_decay": 1e-4,
        "label_smoothing": 0.0,
        "horizontal_flip": False,
        "freeze_backbone": True,
        "random_seed": 42,
        "optimizer": "Adam",
        "input_size": [224, 224],
    }
    (root / "training_summary.json").write_text(
        json.dumps(
            {
                "success": True,
                "manifest": str(manifest),
                "root_initialization_mode": "imagenet_backbone_random_identity_head",
                "epochs": 5,
                "elapsed_seconds": 1.5,
                "best_val_accuracy": score,
                "training_hyperparameters": training_hyperparameters,
            }
        ),
        encoding="utf-8",
    )
    image = np.full((64, 96, 3), 180, dtype=np.uint8)
    output_files = ["reid_confusion_matrix.png", "reid_errors_or_samples.jpg"]
    for name in output_files:
        if not cv2.imwrite(str(evaluation / name), image):
            raise RuntimeError(f"无法写入测试图片: {name}")
    (evaluation / "evaluation_summary.json").write_text(
        json.dumps(
            {
                "success": True,
                "checkpoint": str(root / "best_model_state.pt"),
                "manifest": str(manifest),
                "split_policy": "synthetic temporal validation",
                "class_names": ["A1", "A2"],
                "image_count": sum(
                    row["split"] == "val"
                    for row in csv.DictReader(manifest.open(encoding="utf-8"))
                ),
                "top1_accuracy": score,
                "top3_accuracy": 1.0,
                "mean_confidence": 0.9,
                "per_class": {
                    "A1": {"correct": int(score * 10), "count": 10, "accuracy": score},
                    "A2": {"correct": int(score * 10), "count": 10, "accuracy": score},
                },
                "output_files": output_files,
            }
        ),
        encoding="utf-8",
    )


def main() -> int:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        manual_manifest = root / "manual_manifest.csv"
        manual_manifest.write_text(
            "path,label,split\n"
            "manual-train-a1.jpg,A1,train\n"
            "manual-train-a2.jpg,A2,train\n"
            "shared-val-a1.jpg,A1,val\n"
            "shared-val-a2.jpg,A2,val\n",
            encoding="utf-8",
        )
        pseudolabel_manifest = root / "pseudolabel_manifest.csv"
        pseudolabel_manifest.write_text(
            "path,label,split\n"
            "pseudo-train-a1.jpg,A1,train\n"
            "pseudo-train-a2.jpg,A2,train\n"
            "shared-val-a1.jpg,A1,val\n"
            "shared-val-a2.jpg,A2,val\n",
            encoding="utf-8",
        )
        _make_variant(root / "weak", manual_manifest, 0.85)
        _make_variant(root / "strong", pseudolabel_manifest, 0.99)
        author = json.loads(
            (root / "strong" / "evaluation" / "evaluation_summary.json").read_text()
        )
        for item in author["per_class"].values():
            item["accuracy"] = 0.98
        author["top1_accuracy"] = 0.98
        author_path = root / "author_summary.json"
        author_path.write_text(json.dumps(author), encoding="utf-8")
        report = build_reid_repair_selection_report(
            [("weak", root / "weak"), ("strong", root / "strong")],
            author_summary=author_path,
            author_training_macro_reference=0.98,
            author_training_reference_source="synthetic-author-curve.json",
        )
        assert report["selected_name"] == "strong"
        assert report["quality_passed"] is True
        assert report["test_used_for_selection"] is False
        assert report["cross_session_used_for_selection"] is False
        assert report["shared_manifest"] is None
        assert report["shared_validation_manifest_fingerprint"]["row_count"] == 2
        assert len(report["candidate_manifests"]) == 2

        failed = build_reid_repair_selection_report(
            [("weak", root / "weak")],
            author_summary=author_path,
            author_training_macro_reference=0.98,
            author_training_reference_source="synthetic-author-curve.json",
        )
        assert failed["quality_passed"] is False

        changed_manifest = root / "changed_validation_manifest.csv"
        changed_manifest.write_text(
            "path,label,split\n"
            "other-train-a1.jpg,A1,train\n"
            "other-train-a2.jpg,A2,train\n"
            "shared-val-a1.jpg,A1,val\n"
            "changed-val-a2.jpg,A2,val\n",
            encoding="utf-8",
        )
        _make_variant(root / "changed_validation", changed_manifest, 1.0)
        try:
            build_reid_repair_selection_report(
                [
                    ("weak", root / "weak"),
                    ("changed_validation", root / "changed_validation"),
                ],
                author_summary=author_path,
            )
        except RuntimeError as error:
            assert "val样本和标签" in str(error)
        else:
            raise AssertionError("验证集内容不同的ReID候选必须被拒绝")
    print("REID_REPAIR_SELECTION_TEST_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
