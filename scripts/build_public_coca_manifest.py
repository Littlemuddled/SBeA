#!/usr/bin/env python3
"""从四路公开单会话视频的YOLACT结果生成论文规模COCA来源manifest。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.data_tools.coca_sources import load_coca_source_manifest  # noqa: E402


AUTHOR_LENGTH_COUNTS = {
    "train": {"15": 497, "16": 488, "17": 482, "18": 533},
    "valid": {"15": 4, "16": 6, "17": 5, "18": 5},
    "test": {"15": 3, "16": 4, "17": 7, "18": 6},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--selection-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-frames", type=int, default=1800)
    parser.add_argument("--expected-animals", type=int, default=2)
    parser.add_argument("--target-animals", type=int, default=2)
    return parser.parse_args()


def _source(
    *,
    camera: int,
    split: str,
    video_root: Path,
    prediction_root: Path,
    length_counts: dict[str, int],
    seed: int,
    valid_ranges: list[list[int]],
) -> dict:
    source = {
        "name": f"public_camera_{camera}_{split}",
        "split": split,
        "video": str(video_root / f"valid_seg-1-mouse-day1-camera-{camera}.avi"),
        "segmentation_json": str(prediction_root / f"camera-{camera}" / "all_self_mask.json"),
        "video_start_frame": 0,
        "segmentation_start_index": 0,
        "source_frame_count": 1800,
        "valid_ranges": valid_ranges,
        "length_counts": length_counts,
        "random_seed": seed,
    }
    if split == "train":
        # 训练集允许同一训练会话以不同轨迹重复增强；它永远不会进入valid/test。
        source["sampling"] = "with_replacement"
    else:
        # 验证和测试片段本身也不能重叠，避免重复帧让指标虚高。
        source["sampling"] = "disjoint"
        source["clip_stride"] = 18
    return source


def main() -> int:
    args = parse_args()
    report = json.loads(args.selection_report.read_text(encoding="utf-8"))
    if report.get("success") is not True or report.get("quality_passed") is not True:
        raise RuntimeError("Selected YOLACT report did not pass its quality gate")
    if report.get("selection_split") != "valid" or report.get("test_used_for_selection") is not False:
        raise RuntimeError("YOLACT checkpoint was not selected by valid-only protocol")
    selected = Path(report["selected_checkpoint"]).resolve()

    valid_ranges_by_camera: dict[int, list[list[int]]] = {}
    for camera in range(1, 5):
        summary_path = args.prediction_root / f"camera-{camera}" / "yolact_video_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("success") is not True:
            raise RuntimeError(f"YOLACT source camera-{camera} is not successful")
        if summary.get("frame_count") != args.expected_frames:
            raise RuntimeError(f"YOLACT source camera-{camera} has wrong frame count")
        if summary.get("animal_count") != args.expected_animals:
            raise RuntimeError(f"YOLACT source camera-{camera} has wrong animal count")
        if summary.get("source_mining_mode") is not True:
            raise RuntimeError(f"YOLACT source camera-{camera} was not mined with strict ranges")
        ranges = summary.get("valid_ranges")
        if not isinstance(ranges, list) or not ranges:
            raise RuntimeError(f"YOLACT source camera-{camera} has no valid ranges")
        valid_ranges_by_camera[camera] = ranges
        if Path(summary["checkpoint"]).resolve() != selected:
            raise RuntimeError(f"YOLACT source camera-{camera} used a different checkpoint")
        metadata = summary.get("checkpoint_metadata", {})
        if metadata.get("format") != "sbea_training_checkpoint":
            raise RuntimeError(f"YOLACT source camera-{camera} lost checkpoint provenance")
        for relative in summary.get("output_files", []):
            output = summary_path.parent / relative
            if not output.is_file() or output.stat().st_size == 0:
                raise RuntimeError(f"YOLACT source output is missing: {output}")

    # 两个train相机的计数相加后逐长度严格等于作者公开2,000个clip的分布。
    train_camera_1 = {"15": 249, "16": 244, "17": 241, "18": 266}
    train_camera_2 = {
        key: AUTHOR_LENGTH_COUNTS["train"][key] - train_camera_1[key]
        for key in AUTHOR_LENGTH_COUNTS["train"]
    }
    manifest = {
        "version": 1,
        "target_animal_count": args.target_animals,
        "description": "Public full YOLACT-selected masks to session-isolated Python COCA",
        "provenance": {
            "selection_report": str(args.selection_report.resolve()),
            "selected_checkpoint": str(selected),
            "selected_iteration": report.get("selected_iteration"),
            "author_public_clip_length_counts": AUTHOR_LENGTH_COUNTS,
            "public_data_limitation": (
                "The four released source videos are synchronized cameras from one day. "
                "Camera sessions are isolated by split, but a different recording day is not public."
            ),
        },
        "sources": [
            _source(
                camera=1,
                split="train",
                video_root=args.video_root,
                prediction_root=args.prediction_root,
                length_counts=train_camera_1,
                seed=4201,
                valid_ranges=valid_ranges_by_camera[1],
            ),
            _source(
                camera=2,
                split="train",
                video_root=args.video_root,
                prediction_root=args.prediction_root,
                length_counts=train_camera_2,
                seed=4202,
                valid_ranges=valid_ranges_by_camera[2],
            ),
            _source(
                camera=3,
                split="valid",
                video_root=args.video_root,
                prediction_root=args.prediction_root,
                length_counts=AUTHOR_LENGTH_COUNTS["valid"],
                seed=4203,
                valid_ranges=valid_ranges_by_camera[3],
            ),
            _source(
                camera=4,
                split="test",
                video_root=args.video_root,
                prediction_root=args.prediction_root,
                length_counts=AUTHOR_LENGTH_COUNTS["test"],
                seed=4204,
                valid_ranges=valid_ranges_by_camera[4],
            ),
        ],
    }
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite COCA source manifest: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    sources, plans, resolved = load_coca_source_manifest(temporary)
    observed = {str(length): 0 for length in range(15, 19)}
    for plan in plans:
        observed[str(plan.length)] += 1
    expected_total = {
        key: sum(split[key] for split in AUTHOR_LENGTH_COUNTS.values())
        for key in observed
    }
    if observed != expected_total:
        raise RuntimeError(f"COCA public length distribution mismatch: {observed} != {expected_total}")
    temporary.replace(args.output)
    result = {
        "success": True,
        "manifest": str(args.output.resolve()),
        "source_count": len(sources),
        "clip_count": len(plans),
        "generated_frame_count": resolved["generated_frame_count"],
        "split_clip_counts": resolved["split_clip_counts"],
        "clip_length_counts": observed,
        "split_session_overlap": resolved["split_session_overlap"],
    }
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
