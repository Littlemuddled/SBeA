#!/usr/bin/env python3
"""YTVIS→逐帧 COCO 零拷贝转换的最小回归测试。"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_util

from sbea_linux.data_tools.ytvis import convert_split


def encoded_mask(mask: np.ndarray) -> dict[str, object]:
    encoded = mask_util.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {
        "size": list(encoded["size"]),
        "counts": encoded["counts"].decode("ascii"),
    }


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sbea-ytvis-coco-") as temporary:
        root = Path(temporary)
        images = root / "images" / "clip"
        images.mkdir(parents=True)
        for index in range(2):
            frame = np.full((24, 32, 3), 30 + index * 40, dtype=np.uint8)
            if not cv2.imwrite(str(images / f"{index:03d}.jpg"), frame):
                raise RuntimeError("Cannot create test JPG")
        mask = np.zeros((24, 32), dtype=np.uint8)
        mask[4:18, 6:24] = 1
        rle = encoded_mask(mask)
        payload = {
            "videos": [
                {
                    "id": 7,
                    "width": 32,
                    "height": 24,
                    "length": 2,
                    "file_names": ["clip/000.jpg", "clip/001.jpg"],
                }
            ],
            "annotations": [
                {
                    "id": 11,
                    "video_id": 7,
                    "category_id": 1,
                    "segmentations": [rle, None],
                    "bboxes": [[6, 4, 18, 14], None],
                    "areas": [252, None],
                    "iscrowd": 0,
                }
            ],
            "categories": [{"id": 1, "name": "mouse"}],
        }
        source = root / "source.json"
        source.write_text(json.dumps(payload), encoding="utf-8")
        output = root / "instances.json"
        summary = convert_split(
            annotation_path=source,
            image_root=root / "images",
            output_path=output,
        )
        converted = json.loads(output.read_text(encoding="utf-8"))
        assert summary["image_count"] == 2
        assert summary["annotation_count"] == 1
        assert summary["empty_track_frames"] == 1
        assert converted["annotations"][0]["source_track_id"] == 11
        assert converted["images"][1]["frame_index"] == 1
    print("YTVIS to COCO conversion regression passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
