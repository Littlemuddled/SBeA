#!/usr/bin/env python3
"""用可控遮挡夹具回归COCA全量独立验收器。"""

from __future__ import annotations

import copy
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sbea.coca import CocaClip, ytvos_annotation
from training.evaluation.coca import audit_clip_diagnostics, audit_split


def fixture(root: Path) -> tuple[dict, dict]:
    length, animals, height, width = 2, 2, 8, 8
    full = np.zeros((length, animals, height, width), dtype=bool)
    full[:, 0, 2:6, 1:5] = True
    full[:, 1, 2:6, 3:7] = True
    visible = full.copy()
    # animal 1在前景，animal 0扣除被遮挡区域。
    visible[:, 0] &= ~full[:, 1]
    centers = np.asarray(
        [[[3.0, 4.0], [5.0, 4.0]], [[3.5, 4.0], [4.5, 4.0]]],
        dtype=np.float64,
    )
    overlap = (full.sum(axis=1) > 1).sum(axis=(1, 2)).astype(np.int64)
    frames = []
    for frame_index in range(length):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[visible[frame_index, 0]] = (20, 180, 20)
        frame[visible[frame_index, 1]] = (180, 20, 20)
        frames.append(frame)
    clip = CocaClip(frames, visible, full, centers, overlap)
    dataset = ytvos_annotation(clip, "train", 1, "mouse")
    image_root = root / "train" / "JPEGImages" / "video_0001"
    image_root.mkdir(parents=True)
    for frame_index, frame in enumerate(frames):
        assert cv2.imwrite(str(image_root / f"{frame_index:06d}.jpg"), frame)

    diagnostic_root = root / "diagnostics" / "clips"
    diagnostic_root.mkdir(parents=True)
    np.savez_compressed(
        diagnostic_root / "fixture_clip_0000.npz",
        visible_masks=visible,
        full_masks=full,
        centers_xy=centers,
        overlap_pixels=overlap,
    )
    visible_pixels = visible.sum(axis=(2, 3))
    jumps = np.linalg.norm(np.diff(centers, axis=0), axis=2)
    diagnostic = {
        "source_name": "fixture",
        "split": "train",
        "clip_index": 0,
        "source_frame_start": 0,
        "source_frame_stop": length,
        "mask_frame_start": 0,
        "mask_frame_stop": length,
        "frame_count": length,
        "trajectory_attempts": 1,
        "rejected_trajectory_count": 0,
        "target_splits": ["train"],
        "source_mask_pixels_min": int(full.sum(axis=(2, 3)).min()),
        "visible_mask_pixels_min": int(visible_pixels.min()),
        "visible_to_full_ratio_min": float(
            (visible_pixels / full.sum(axis=(2, 3))).min()
        ),
        "overlap_frame_count": int((overlap > 0).sum()),
        "maximum_overlap_pixels": int(overlap.max()),
        "middle_frame_overlap_pixels": int(overlap[length // 2]),
        "maximum_center_jump_px": float(jumps.max()),
    }
    summary = {
        "clip_diagnostics": [diagnostic],
        "visible_mask_pixels_min": diagnostic["visible_mask_pixels_min"],
        "minimum_visible_mask_fraction_configured": 0.05,
        "visible_to_full_ratio_min": diagnostic["visible_to_full_ratio_min"],
        "overlap_frame_count": diagnostic["overlap_frame_count"],
        "maximum_overlap_pixels": diagnostic["maximum_overlap_pixels"],
        "middle_frame_overlap_pixels": diagnostic["middle_frame_overlap_pixels"],
        "maximum_center_jump_px": diagnostic["maximum_center_jump_px"],
    }
    return dataset, summary


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sbea-coca-strict-") as temporary:
        root = Path(temporary)
        dataset, summary = fixture(root)
        split_report = audit_split(
            dataset_root=root,
            split="train",
            generated=dataset,
            reference=dataset,
        )
        assert split_report["decoded_image_count"] == 2
        diagnostic_report = audit_clip_diagnostics(
            dataset_root=root,
            summary=summary,
            generated_by_split={"train": dataset},
        )
        assert diagnostic_report["clip_npz_count"] == 1
        assert diagnostic_report["rle_mask_pixel_comparison_count"] == 4

        bad_bbox = copy.deepcopy(dataset)
        bad_bbox["annotations"][0]["bboxes"][0][2] += 1.0
        try:
            audit_split(
                dataset_root=root,
                split="train",
                generated=bad_bbox,
                reference=dataset,
            )
        except AssertionError:
            pass
        else:
            raise AssertionError("严格COCA验收接受了与RLE不一致的bbox")

        bad_rle = copy.deepcopy(dataset)
        bad_rle["annotations"][0]["segmentations"][0] = copy.deepcopy(
            dataset["annotations"][1]["segmentations"][0]
        )
        try:
            audit_clip_diagnostics(
                dataset_root=root,
                summary=summary,
                generated_by_split={"train": bad_rle},
            )
        except AssertionError:
            pass
        else:
            raise AssertionError("严格COCA验收接受了与NPZ不一致的RLE")

        broken_jpeg = root / "train" / "JPEGImages" / "video_0001" / "000001.jpg"
        broken_jpeg.write_bytes(b"not-a-jpeg")
        try:
            audit_split(
                dataset_root=root,
                split="train",
                generated=dataset,
                reference=dataset,
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError("严格COCA验收接受了不可解码JPEG")
    print("PUBLIC_COCA_STRICT_VALIDATION_OK positive=1 bbox=1 rle=1 jpeg=1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
