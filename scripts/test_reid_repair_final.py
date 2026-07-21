#!/usr/bin/env python3
"""ReID修复跨会话门禁的合成回归测试。"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from sbea_linux.evaluation.reid import _per_class_accuracy
from sbea_linux.evaluation.reid_repair import build_reid_repair_final_report


def _evaluation(checkpoint: Path, manifest: Path, score: float) -> dict:
    return {
        "success": True,
        "checkpoint": str(checkpoint),
        "manifest": str(manifest),
        "class_names": ["A1", "A2"],
        "image_count": 20,
        "top1_accuracy": score,
        "top3_accuracy": min(1.0, score + 0.1),
        "mean_confidence": 0.8,
        "per_class": {
            "A1": {"accuracy": score},
            "A2": {"accuracy": score},
        },
    }


def main() -> int:
    # A1有10张而A2只有2张，宏平均0.65必须与总体0.75保持区别。
    per_class, macro = _per_class_accuracy(
        np.asarray([[8, 2], [1, 1]], dtype=np.int64),
        ["A1", "A2"],
    )
    assert per_class["A1"]["accuracy"] == 0.8
    assert per_class["A2"]["accuracy"] == 0.5
    assert abs(macro - 0.65) < 1e-12

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        checkpoint = root / "selected.pt"
        checkpoint.write_bytes(b"weights")
        manifest = root / "cross_session.csv"
        manifest.write_text("path,label,split\n", encoding="utf-8")
        selection = {
            "success": True,
            "quality_passed": True,
            "test_used_for_selection": False,
            "cross_session_used_for_selection": False,
            "selected_name": "strong",
            "selected_checkpoint": str(checkpoint),
            "selected_hyperparameters": {"learning_rate": 1e-3},
        }
        selection_path = root / "selection.json"
        candidate_path = root / "candidate.json"
        author_path = root / "author.json"
        selection_path.write_text(json.dumps(selection), encoding="utf-8")
        candidate_path.write_text(
            json.dumps(_evaluation(checkpoint, manifest, 0.9)), encoding="utf-8"
        )
        author_path.write_text(
            json.dumps(_evaluation(root / "author.pt", manifest, 0.8)), encoding="utf-8"
        )
        report = build_reid_repair_final_report(
            selection_report_path=selection_path,
            candidate_summary_path=candidate_path,
            author_summary_path=author_path,
            expected_manifest=manifest,
        )
        assert report["quality_passed"] is True
        assert report["cross_session_used_for_selection"] is False

        selection["quality_passed"] = False
        selection_path.write_text(json.dumps(selection), encoding="utf-8")
        failed = build_reid_repair_final_report(
            selection_report_path=selection_path,
            candidate_summary_path=candidate_path,
            author_summary_path=author_path,
            expected_manifest=manifest,
        )
        assert failed["quality_passed"] is False
    print("REID_REPAIR_FINAL_TEST_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
