#!/usr/bin/env python3
"""教师一致伪标签筛选的数据契约回归。"""

from __future__ import annotations

import csv
import hashlib
import json
import tempfile
from pathlib import Path

import cv2

from sbea_linux.data_tools.reid_teacher_filter import (
    build_teacher_consistent_reid_manifest,
)


def main() -> int:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        manifest = root / "source.csv"
        rows = [
            {"path": str(root / "m1.jpg"), "label": "A1", "split": "train"},
            {"path": str(root / "m2.jpg"), "label": "A2", "split": "train"},
            {"path": str(root / "p1.jpg"), "label": "A1", "split": "train"},
            {"path": str(root / "p2.jpg"), "label": "A2", "split": "train"},
            {"path": str(root / "v1.jpg"), "label": "A1", "split": "val"},
            {"path": str(root / "v2.jpg"), "label": "A2", "split": "val"},
        ]
        with manifest.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["path", "label", "split"])
            writer.writeheader()
            writer.writerows(rows)
        summary = root / "alignment.json"
        summary.write_text(
            json.dumps(
                {
                    "success": True,
                    "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                }
            ),
            encoding="utf-8",
        )
        predictions = root / "predictions.csv"
        with predictions.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "path", "group", "label", "teacher_prediction", "confidence", "match"
                ],
            )
            writer.writeheader()
            writer.writerows(
                [
                    {"path": rows[0]["path"], "group": "manual", "label": "A1", "teacher_prediction": "A2", "confidence": 0.9, "match": False},
                    {"path": rows[1]["path"], "group": "manual", "label": "A2", "teacher_prediction": "A2", "confidence": 0.9, "match": True},
                    {"path": rows[2]["path"], "group": "pseudolabel", "label": "A1", "teacher_prediction": "A1", "confidence": 0.8, "match": True},
                    {"path": rows[3]["path"], "group": "pseudolabel", "label": "A2", "teacher_prediction": "A1", "confidence": 0.99, "match": False},
                ]
            )
        output = root / "output"
        result = build_teacher_consistent_reid_manifest(
            source_manifest=manifest,
            alignment_summary=summary,
            alignment_predictions=predictions,
            output_dir=output,
        )
        assert result["manual_train_count"] == 2
        assert result["pseudolabel_retained_count"] == 1
        assert result["pseudolabel_rejected_count"] == 1
        assert result["validation_used_for_filtering"] is False
        output_rows = list(csv.DictReader((output / "manifest.csv").open()))
        assert len(output_rows) == 5
        assert {row["path"] for row in output_rows if row["split"] == "val"} == {
            rows[4]["path"], rows[5]["path"]
        }
        image = cv2.imread(str(output / "teacher_consistent_manifest.png"))
        assert image is not None and image.size > 0 and float(image.std()) > 1e-3
    print("REID_TEACHER_FILTER_TEST_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
