#!/usr/bin/env python3
"""独立评价汇总器的最小正例和路径逃逸负例。"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sbea_linux.evaluation.aggregate import EVALUATION_NAMES, audit_model_evaluations


def _summary(name: str) -> dict:
    common = {"success": True, "output_files": ["visual.png"]}
    if name.startswith("yolact_"):
        return {
            **common,
            "coco_segmentation": {"AP_50_95": 0.3, "AP_50": 0.7},
            "hungarian_mask_iou": {"mean": 0.8},
        }
    if name.startswith("vistr_"):
        return {
            **common,
            "mean_matched_iou": 0.75,
            "mean_matched_dice": 0.84,
            "recall_iou50": 0.9,
        }
    if name == "reid_cross_session":
        return {**common, "top1_accuracy": 0.82, "top3_accuracy": 0.97}
    return {
        **common,
        "latest_metrics": {"Train error(px)": 4.2, "Test error(px)": 6.8},
    }


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sbea-model-eval-audit-") as temporary:
        root = Path(temporary)
        image = np.zeros((80, 120, 3), dtype=np.uint8)
        image[:, :60] = (30, 180, 40)
        image[:, 60:] = (210, 40, 180)
        for name in EVALUATION_NAMES:
            directory = root / "evaluation" / name
            directory.mkdir(parents=True)
            if not cv2.imwrite(str(directory / "visual.png"), image):
                raise RuntimeError("测试图片写入失败")
            (directory / "evaluation_summary.json").write_text(
                json.dumps(_summary(name)), encoding="utf-8"
            )
        result = audit_model_evaluations(output_root=root)
        assert result["success"] is True
        assert (root / "evaluation" / "MODEL_EVALUATION_REPORT.json").is_file()
        assert (root / "evaluation" / "MODEL_EVALUATION_DASHBOARD.png").is_file()

        bad = root / "evaluation" / "yolact_valid" / "evaluation_summary.json"
        value = json.loads(bad.read_text(encoding="utf-8"))
        value["output_files"] = ["../outside.png"]
        bad.write_text(json.dumps(value), encoding="utf-8")
        failed = False
        try:
            audit_model_evaluations(
                output_root=root,
                required=("yolact_valid",),
                write_outputs=False,
            )
        except RuntimeError:
            failed = True
        assert failed, "目录逃逸负例必须失败"
    print("MODEL_EVALUATION_AUDIT_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
