#!/usr/bin/env python3
"""COCA多会话manifest、可变长度和内容级防泄漏回归。"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.coca import encode_mask  # noqa: E402
from sbea_linux.data_tools.coca_sources import load_coca_source_manifest  # noqa: E402


def _write_source(root: Path, name: str, seed: int, frame_count: int = 12) -> tuple[Path, Path]:
    """生成像素和mask均不同的连续会话，避免测试夹具自身触发重复哈希。"""

    height, width = 80, 120
    video = root / f"{name}.mp4"
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError("Cannot create COCA manifest test video")
    segmentations = []
    for frame_index in range(frame_count):
        frame = np.full((height, width, 3), 18 + seed * 7, dtype=np.uint8)
        packed = []
        for animal in range(2):
            mask = np.zeros((height, width), dtype=np.uint8)
            center = (24 + animal * 66 + (seed % 3), 27 + animal * 22)
            cv2.ellipse(mask, center, (13, 8), seed * 3, 0, 360, 1, -1)
            frame[mask.astype(bool)] = (
                40 + seed * 11,
                90 + animal * 70,
                210 - seed * 9,
            )
            packed.append(encode_mask(mask.astype(bool)))
        cv2.putText(
            frame,
            f"{name}:{frame_index}",
            (3, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.28,
            (240, 240, 240),
            1,
        )
        writer.write(frame)
        segmentations.append(packed)
    writer.release()
    masks = root / f"{name}.json"
    masks.write_text(
        json.dumps({"annotations": [{"segmentations": segmentations}]}), encoding="utf-8"
    )
    return video, masks


def _source(name: str, split: str, video: Path, masks: Path, **extra: object) -> dict:
    return {
        "name": name,
        "split": split,
        "video": str(video),
        "segmentation_json": str(masks),
        "source_frame_count": 12,
        **extra,
    }


def _expect_rejected(path: Path, text: str) -> None:
    try:
        load_coca_source_manifest(path)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        if text.lower() not in str(exc).lower():
            raise AssertionError(f"Unexpected rejection: {exc}") from exc
    else:
        raise AssertionError(f"Expected COCA manifest rejection containing {text!r}")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sbea_coca_manifest_") as temporary:
        root = Path(temporary)
        train_video, train_masks = _write_source(root, "train_session", 1)
        valid_video, valid_masks = _write_source(root, "valid_session", 2)
        test_video, test_masks = _write_source(root, "test_session", 3)
        manifest = root / "sources.json"
        manifest.write_text(
            json.dumps(
                {
                    "version": 1,
                    "sources": [
                        _source(
                            "train_session",
                            "train",
                            train_video,
                            train_masks,
                            sampling="with_replacement",
                            length_counts={"3": 2, "4": 2},
                        ),
                        _source(
                            "valid_session",
                            "valid",
                            valid_video,
                            valid_masks,
                            sampling="disjoint",
                            clip_stride=4,
                            length_counts={"3": 2},
                        ),
                        _source(
                            "test_session",
                            "test",
                            test_video,
                            test_masks,
                            sampling="disjoint",
                            clip_stride=4,
                            length_counts={"3": 2},
                        ),
                    ],
                }
            ),
            encoding="utf-8",
        )
        sources, plans, resolved = load_coca_source_manifest(manifest)
        assert len(sources) == 3 and len(plans) == 8
        assert resolved["split_session_overlap"] is False
        assert resolved["split_clip_counts"] == {"train": 4, "valid": 2, "test": 2}

        output = root / "output"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "generate_coca_vis_dataset.py"),
                "--source-manifest",
                str(manifest),
                "--output-dir",
                str(output),
                "--category-name",
                "mouse",
                "--random-seed",
                "42",
                "--background-sample-count",
                "6",
                "--minimum-visible-mask-fraction",
                "0.05",
            ],
            cwd=ROOT,
            check=True,
        )
        summary = json.loads((output / "coca_summary.json").read_text(encoding="utf-8"))
        assert summary["success"] is True
        assert summary["source_mode"] == "session_manifest"
        assert summary["split_session_overlap"] is False
        assert summary["background_mode"] == "source_session_sampled_masked_median"
        assert summary["background_sample_count_requested"] == 6
        assert len(summary["source_backgrounds"]) == 3
        assert summary["minimum_visible_mask_fraction_configured"] == 0.05
        assert summary["visible_to_full_ratio_min"] >= 0.05
        assert summary["split_video_counts"] == {"train": 4, "valid": 2, "test": 2}
        assert summary["clip_length_distribution"] == {"3": 6, "4": 2}
        assert summary["generated_frame_count"] == 26
        assert summary["maximum_overlap_pixels"] > 0
        for split, expected in (("train", 4), ("valid", 2), ("test", 2)):
            annotation = output / "annotations" / f"instances_{split}_sub.json"
            payload = json.loads(annotation.read_text(encoding="utf-8"))
            assert len(payload["videos"]) == expected
            assert len(payload["annotations"]) == expected * 2
        samples = sorted((output / "train" / "JPEGImages").rglob("*.jpg"))
        assert samples and all(cv2.imread(str(path)) is not None for path in samples)
        assert cv2.imread(str(output / "estimated_background.png")) is not None
        assert cv2.imread(str(output / "coca_source_backgrounds.jpg")) is not None
        backgrounds = sorted((output / "diagnostics" / "backgrounds").glob("*.png"))
        assert len(backgrounds) == 3
        # 来源动物在夹具中固定不动；完整会话masked median必须通过inpaint移除它们。
        seed_by_name = {"train_session": 1, "valid_session": 2, "test_session": 3}
        for path in backgrounds:
            seed = seed_by_name[path.stem]
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            assert image is not None
            base = 18 + seed * 7
            for center in ((24 + (seed % 3), 27), (90 + (seed % 3), 49)):
                x, y = center
                pixel = image[y, x].astype(np.int32)
                assert float(np.abs(pixel - base).mean()) < 25.0

        # 即使复制并改名，同一视频内容也不能跨split；检查发生在任何输出目录创建之前。
        copied = root / "copied_train_video.mp4"
        shutil.copyfile(train_video, copied)
        duplicate_manifest = root / "duplicate.json"
        duplicate_manifest.write_text(
            json.dumps(
                {
                    "version": 1,
                    "sources": [
                        _source("train", "train", train_video, train_masks, clip_count=1),
                        _source("valid", "valid", copied, valid_masks, clip_count=1),
                        _source("test", "test", test_video, test_masks, clip_count=1),
                    ],
                }
            ),
            encoding="utf-8",
        )
        _expect_rejected(duplicate_manifest, "duplicate video content")

        leaking_payload = json.loads(manifest.read_text(encoding="utf-8"))
        leaking_payload["sources"][1]["sampling"] = "with_replacement"
        leaking_manifest = root / "leaking_eval.json"
        leaking_manifest.write_text(json.dumps(leaking_payload), encoding="utf-8")
        _expect_rejected(leaking_manifest, "cannot sample with replacement")

        # 来源JSON可以保留被模型明确拒绝的帧，但采样计划只能落在已审计的连续有效区间。
        mined_payload = json.loads(train_masks.read_text(encoding="utf-8"))
        mined_payload["annotations"][0]["segmentations"][4] = [None, None]
        mined_payload["annotations"][0]["segmentations"][5] = [None, None]
        mined_masks = root / "train_session_mined.json"
        mined_masks.write_text(json.dumps(mined_payload), encoding="utf-8")
        mined_manifest = root / "mined_ranges.json"
        mined_manifest.write_text(
            json.dumps(
                {
                    "version": 1,
                    "sources": [
                        _source(
                            "mined_train",
                            "train",
                            train_video,
                            mined_masks,
                            sampling="with_replacement",
                            clip_count=20,
                            clip_length_min=3,
                            clip_length_max=3,
                            valid_ranges=[[0, 4], [6, 12]],
                        ),
                        _source(
                            "valid", "valid", valid_video, valid_masks,
                            clip_count=1, clip_length_min=3, clip_length_max=3,
                        ),
                        _source(
                            "test", "test", test_video, test_masks,
                            clip_count=1, clip_length_min=3, clip_length_max=3,
                        ),
                    ],
                }
            ),
            encoding="utf-8",
        )
        _, mined_plans, _ = load_coca_source_manifest(mined_manifest)
        train_plans = [plan for plan in mined_plans if plan.split == "train"]
        assert len(train_plans) == 20
        assert all(
            (0 <= plan.source_frame_start and plan.source_frame_start + plan.length <= 4)
            or (6 <= plan.source_frame_start and plan.source_frame_start + plan.length <= 12)
            for plan in train_plans
        )
        invalid_range_payload = json.loads(mined_manifest.read_text(encoding="utf-8"))
        invalid_range_payload["sources"][0]["valid_ranges"] = [[0, 7]]
        invalid_range_manifest = root / "invalid_mined_range.json"
        invalid_range_manifest.write_text(json.dumps(invalid_range_payload), encoding="utf-8")
        _expect_rejected(invalid_range_manifest, "invalid RLE")

        print(
            json.dumps(
                {
                    "success": True,
                    "source_count": len(sources),
                    "clip_count": len(plans),
                    "generated_frame_count": summary["generated_frame_count"],
                    "split_video_counts": summary["split_video_counts"],
                    "duplicate_content_rejected": True,
                    "evaluation_reuse_rejected": True,
                    "invalid_source_frames_excluded": True,
                },
                ensure_ascii=False,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
