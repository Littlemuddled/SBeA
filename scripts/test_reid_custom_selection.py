#!/usr/bin/env python3
"""自定义ReID valid-only选模的合成契约回归。"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.evaluation.reid_custom_selection import (
    build_custom_reid_selection_report,
)


def write_candidate(
    root: Path, name: str, manifest: Path, macro_values: tuple[float, float], split: str = "val"
) -> Path:
    model_root = root / name
    evaluation = model_root / "evaluation"
    evaluation.mkdir(parents=True)
    checkpoint = model_root / "best_model_state.pt"
    checkpoint.write_bytes(b"checkpoint")
    (model_root / "training_summary.json").write_text(
        json.dumps(
            {
                "success": True,
                "training_hyperparameters": {"learning_rate": 1e-4, "epochs": 60},
            }
        ),
        encoding="utf-8",
    )
    if not cv2.imwrite(
        str(evaluation / "reid_confusion_matrix.png"),
        np.full((32, 32, 3), 127, dtype=np.uint8),
    ):
        raise RuntimeError("Unable to write synthetic ReID image")
    (evaluation / "validation_predictions.csv").write_text("x\n", encoding="utf-8")
    summary = {
        "success": True,
        "split": split,
        "manifest": str(manifest),
        "checkpoint": str(checkpoint),
        "class_names": ["mouse_01", "mouse_02"],
        "image_count": 20,
        "top1_accuracy": sum(macro_values) / 2,
        "top3_accuracy": 1.0,
        "per_class": {
            "mouse_01": {"accuracy": macro_values[0]},
            "mouse_02": {"accuracy": macro_values[1]},
        },
        "output_files": ["validation_predictions.csv", "reid_confusion_matrix.png"],
    }
    path = evaluation / "evaluation_summary.json"
    path.write_text(json.dumps(summary), encoding="utf-8")
    return path


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sbea-reid-custom-select-") as temporary:
        root = Path(temporary)
        manifest = root / "valid.csv"
        manifest.write_text("path,label,split\n", encoding="utf-8")
        weak = write_candidate(root, "weak", manifest, (0.7, 0.8))
        strong = write_candidate(root, "strong", manifest, (0.95, 0.85))
        report = build_custom_reid_selection_report(
            [("weak", weak), ("strong", strong)], minimum_macro_top1=0.85
        )
        if report["selected_name"] != "strong" or report["quality_passed"] is not True:
            raise AssertionError(report)
        test_summary = write_candidate(root, "test_leak", manifest, (1.0, 1.0), split="test")
        try:
            build_custom_reid_selection_report(
                [("strong", strong), ("test_leak", test_summary)], minimum_macro_top1=0.85
            )
        except RuntimeError as error:
            if "不是成功的valid评价" not in str(error):
                raise
        else:
            raise AssertionError("Test summary was accepted for ReID model selection")

        selection_root = root / "selection"
        completed = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "select_reid_checkpoint.py"),
                "--candidate",
                f"weak={weak}",
                "--candidate",
                f"strong={strong}",
                "--minimum-macro-top1",
                "0.85",
                "--output-dir",
                str(selection_root),
            ],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if completed.returncode != 0:
            raise AssertionError(completed.stdout)
        expected_outputs = [
            selection_root / "selection_report.json",
            selection_root / "reid_valid_candidates.csv",
            selection_root / "reid_valid_selection.png",
            selection_root / "selected_checkpoint.txt",
        ]
        if any(not path.is_file() or path.stat().st_size == 0 for path in expected_outputs):
            raise AssertionError("ReID selection CLI omitted a required output")
        if cv2.imread(str(expected_outputs[2]), cv2.IMREAD_COLOR) is None:
            raise AssertionError("ReID selection chart cannot be decoded")

    print(
        json.dumps(
            {
                "success": True,
                "selected_name": "strong",
                "quality_passed": True,
                "test_summary_rejected": True,
                "selection_cli_outputs_verified": 4,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
