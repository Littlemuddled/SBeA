#!/usr/bin/env python3
"""ReID时间切分的边界、无重叠和缺帧负例回归。"""

from __future__ import annotations

import csv
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.data_tools.reid_temporal import (
    build_external_reid_manifest,
    build_temporal_reid_manifest,
)


def write_identity(root: Path, animal: str, record: str, count: int) -> None:
    target = root / animal
    target.mkdir(parents=True)
    for frame in range(count):
        image = np.full((40, 40, 3), 20 + frame, dtype=np.uint8)
        path = target / f"{record}-{animal}-20260101_{frame:06d}.jpg"
        assert cv2.imwrite(str(path), image)


def main() -> int:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "source"
        write_identity(source, "A1", "rec1", 10)
        write_identity(source, "A2", "rec2", 10)
        summary = build_temporal_reid_manifest(
            source_root=source, output_dir=root / "output",
            training_fraction=0.8, fps=10.0,
        )
        assert summary["train_image_count"] == 16
        assert summary["validation_image_count"] == 4
        assert summary["path_overlap_count"] == 0
        external = build_external_reid_manifest(
            source_root=source,
            output_dir=root / "external",
            split="test",
        )
        external_rows = list(
            csv.DictReader((root / "external" / "manifest.csv").open())
        )
        assert len(external_rows) == 20
        assert {row["split"] for row in external_rows} == {"test"}
        assert external["used_for_training"] is False
        assert external["used_for_epoch_selection"] is False
        assert cv2.imread(external["visualization"]) is not None
        try:
            build_external_reid_manifest(
                source_root=source,
                output_dir=root / "invalid_external",
                split="val",
            )
        except ValueError:
            pass
        else:
            raise AssertionError("独立ReID外部域不能写成val")
        assert summary["paper_duration_exact"] is False
        assert summary["boundaries"]["A1"]["validation_frame_start"] == 8
        lines = Path(summary["manifest"]).read_text(encoding="utf-8").splitlines()
        assert len(lines) == 21
        assert Path(summary["visualization"]).stat().st_size > 0

        # 删除中间帧后必须失败，不能把有时间洞的数据伪装成连续协议。
        (source / "A2" / "rec2-A2-20260101_000004.jpg").unlink()
        try:
            build_temporal_reid_manifest(
                source_root=source, output_dir=root / "bad", training_fraction=0.8
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError("缺帧ReID时间序列不应通过")
    print("REID_TEMPORAL_MANIFEST_TEST_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
