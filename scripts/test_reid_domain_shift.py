#!/usr/bin/env python3
"""ReID域偏移诊断的合成图片回归测试。"""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import cv2
import numpy as np

from sbea_linux.evaluation.reid_domain_shift import analyze_reid_domain_shift


def _domain(root: Path, name: str, tint: int) -> Path:
    manifest = root / f"{name}.csv"
    rows = []
    for label_index, label in enumerate(("A1", "A2")):
        image_root = root / name / label
        image_root.mkdir(parents=True)
        for index in range(4):
            image = np.zeros((72, 96, 3), dtype=np.uint8)
            image[:, :, label_index] = 150 + index * 5
            image[:, :, 2] = tint
            path = image_root / f"rec-{label}-{index}.jpg"
            if not cv2.imwrite(str(path), image):
                raise RuntimeError(path)
            rows.append({"path": str(path), "label": label, "split": "val"})
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "label", "split"])
        writer.writeheader()
        writer.writerows(rows)
    return manifest


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sbea-reid-domain-") as directory:
        root = Path(directory).resolve()
        first = _domain(root, "reference", 20)
        second = _domain(root, "shifted", 90)
        report = analyze_reid_domain_shift(
            domains=[("reference", first, "val"), ("shifted", second, "val")],
            reference_domain="reference",
            output_dir=root / "output",
            maximum_per_class=3,
        )
        assert report["success"] is True
        assert report["sample_count"] == 12
        assert all(
            item["path_overlap_count"] == 0
            for item in report["path_overlap_checks"]
        )
        for value in report["output_files"]:
            assert Path(value).is_file() and Path(value).stat().st_size > 0
    print("REID_DOMAIN_SHIFT_TEST_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
