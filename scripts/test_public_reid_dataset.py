#!/usr/bin/env python3
"""公开 ReID 批量数据构建器的合成多视角回归测试。"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_util

from sbea_linux.data_tools.reid_dataset import (
    build_public_reid_dataset,
    build_public_reid_domain_dataset,
)
from sbea_linux.evaluation.reid_rebuild import audit_rebuilt_reid_crops


def encode(mask: np.ndarray) -> dict[str, object]:
    value = mask_util.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {"size": list(value["size"]), "counts": value["counts"].decode("ascii")}


def create_session(root: Path, date: str) -> None:
    root.mkdir(parents=True)
    height, width, frames = 72, 96, 10
    for animal_index, animal in enumerate(("A1", "A2"), 1):
        record = f"rec{animal_index}-{animal}-{date}"
        for camera in range(4):
            video = root / f"{record}-camera-{camera}.avi"
            writer = cv2.VideoWriter(
                str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (width, height)
            )
            if not writer.isOpened():
                raise RuntimeError("Synthetic VideoWriter cannot open")
            segmentations = []
            for frame_index in range(frames):
                image = np.full(
                    (height, width, 3),
                    (30 + animal_index * 50 + camera * 10),
                    dtype=np.uint8,
                )
                x1 = 12 + frame_index
                cv2.rectangle(image, (x1, 18), (x1 + 30, 52), (220, 180, 80), -1)
                writer.write(image)
                mask = np.zeros((height, width), dtype=np.uint8)
                mask[18:53, x1 : x1 + 31] = 1
                segmentations.append([encode(mask)])
            writer.release()
            (root / f"{record}-camera-{camera}-correctedresult.json").write_text(
                json.dumps({"annotations": [{"segmentations": segmentations}]}),
                encoding="utf-8",
            )


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sbea-reid-full-") as temporary:
        root = Path(temporary)
        train, validation, output = root / "train_source", root / "val_source", root / "out"
        create_session(train, "20260101")
        create_session(validation, "20260202")
        summary = build_public_reid_dataset(
            train_root=train,
            validation_root=validation,
            output_root=output,
            image_size=64,
            frame_stride=2,
        )
        assert summary["train"]["image_count"] == 10
        assert summary["validation"]["image_count"] == 10
        assert len(list((output / "train").glob("*/*.jpg"))) == 10
        assert len(list((output / "val").glob("*/*.jpg"))) == 10
        assert Path(summary["visualization"]).stat().st_size > 1000
        domain_output = root / "domain-only"
        domain = build_public_reid_domain_dataset(
            source_root=train,
            output_root=domain_output,
            domain_name="synthetic-50cm",
            image_size=64,
            frame_stride=2,
        )
        assert domain["success"] is True
        assert domain["domain"]["image_count"] == 10
        assert len(list((domain_output / "train").glob("*/*.jpg"))) == 10
        assert not (domain_output / "val").exists()
        old_sample = sorted((output / "train").glob("*/*.jpg"))[0]
        old_sample.chmod(0)
        comparison = audit_rebuilt_reid_crops(
            old_root=output,
            rebuilt_root=domain_output,
            output_root=root / "comparison",
            expected_inventory_count=10,
        )
        assert comparison["old_unreadable_mode000_count"] == 1
        assert comparison["mismatch_count"] == 0
    print("public ReID dataset regression passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
