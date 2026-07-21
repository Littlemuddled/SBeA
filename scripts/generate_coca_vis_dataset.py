#!/usr/bin/env python3
"""生成可审计的COCA/YTVOS训练数据；像素算法位于 ``sbea_linux.coca``。"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.coca import (  # noqa: E402
    decode_sbea_segmentation_indices,
    decode_sbea_segmentations,
    estimate_background,
    read_video_frame_indices,
    read_video_frames,
    synthesize_coca_clip,
    ytvos_annotation,
)
from sbea_linux.data_tools.coca_sources import (  # noqa: E402
    CocaClipPlan,
    load_coca_source_manifest,
    sha256_file,
    split_indices,
)
from sbea_linux.visualization.coca import save_coca_previews  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    # 旧参数只用于单视频烟测。正式任务应使用source-manifest按完整会话划分split。
    parser.add_argument("--video", type=Path)
    parser.add_argument("--segmentation-json", type=Path)
    parser.add_argument("--source-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument(
        "--mask-start-frame",
        type=int,
        default=0,
        help="Mask index corresponding to --start-frame in the source video",
    )
    parser.add_argument(
        "--frame-count",
        type=int,
        default=9,
        help="Legacy single-video clip length; manifests configure length per source",
    )
    parser.add_argument("--clip-count", type=int, default=1)
    parser.add_argument("--clip-stride", type=int)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--category-name", default="mouse")
    parser.add_argument(
        "--maximum-trajectory-attempts",
        type=int,
        default=16,
        help="Deterministic rejection-sampling limit for non-empty visible masks",
    )
    parser.add_argument(
        "--minimum-visible-mask-fraction",
        type=float,
        default=0.0,
        help="Reject a trajectory when any visible mask is below this full-mask fraction",
    )
    parser.add_argument(
        "--background-sample-count",
        type=int,
        default=120,
        help="Frames sampled across each complete manifest source for background estimation",
    )
    parser.add_argument(
        "--target-animal-count",
        type=int,
        help="Replicate a one-animal source into this many synthetic instances",
    )
    return parser.parse_args()


def empty_dataset(category_name: str) -> dict[str, Any]:
    return {
        "videos": [],
        "annotations": [],
        "categories": [{"id": 1, "name": category_name, "supercategory": "animal"}],
    }


def append_dataset(target: dict[str, Any], source: dict[str, Any]) -> None:
    target["videos"].extend(source["videos"])
    target["annotations"].extend(source["annotations"])


def write_annotation(path: Path, dataset: dict[str, Any]) -> None:
    if not dataset["videos"] or not dataset["annotations"]:
        raise RuntimeError(f"Refusing to write an empty COCA split: {path}")
    path.write_text(json.dumps(dataset, separators=(",", ":")), encoding="utf-8")


def _legacy_work_items(args: argparse.Namespace) -> tuple[list[tuple[Any, CocaClipPlan, list[str]]], dict]:
    """保留旧单视频入口，但明确标记存在会话级split泄漏。"""

    if args.video is None or args.segmentation_json is None:
        raise ValueError("Legacy COCA mode requires --video and --segmentation-json")
    clip_length = args.frame_count
    stride = args.clip_stride or clip_length
    if args.start_frame < 0 or args.mask_start_frame < 0 or clip_length < 3:
        raise ValueError("starts must be non-negative and clip length at least three")
    if args.clip_count < 1 or stride < clip_length:
        raise ValueError("clip-count must be positive and clip-stride at least clip length")
    assignments = split_indices(
        args.clip_count, args.validation_fraction, args.test_fraction, args.random_seed
    )
    clip_to_splits: dict[int, list[str]] = {index: [] for index in range(args.clip_count)}
    for split, indices in assignments.items():
        for index in indices:
            clip_to_splits[index].append(split)
    source = SimpleNamespace(
        name="legacy_single_source",
        video=args.video.expanduser().resolve(),
        segmentation_json=args.segmentation_json.expanduser().resolve(),
    )
    items = []
    for index in range(args.clip_count):
        offset = index * stride
        plan = CocaClipPlan(
            source_index=0,
            source_name=source.name,
            split="legacy",
            clip_index=index,
            source_frame_start=args.start_frame + offset,
            mask_frame_start=args.mask_start_frame + offset,
            length=clip_length,
            random_seed=args.random_seed + index * 1009,
        )
        items.append((source, plan, clip_to_splits[index]))
    metadata = {
        "source_mode": "legacy_single_video",
        "source_count": 1,
        "source_animal_count": None,
        "animal_count": args.target_animal_count,
        "split_clip_indices": assignments,
        "split_session_overlap": True,
        "split_source_overlap": args.clip_count == 1,
        "split_contract": (
            "single-clip smoke duplicates source across splits"
            if args.clip_count == 1
            else "frame intervals are disjoint, but all splits share one continuous session"
        ),
        "source_frame_start": args.start_frame,
        "source_frame_stop": args.start_frame + (args.clip_count - 1) * stride + clip_length,
        "mask_frame_start": args.mask_start_frame,
        "mask_frame_stop": args.mask_start_frame + (args.clip_count - 1) * stride + clip_length,
        "clip_stride": stride,
        "video": str(source.video),
        "segmentation_json": str(source.segmentation_json),
    }
    return items, metadata


def _manifest_work_items(args: argparse.Namespace) -> tuple[list[tuple[Any, CocaClipPlan, list[str]]], dict]:
    sources, plans, resolved = load_coca_source_manifest(
        args.source_manifest, default_seed=args.random_seed
    )
    items = [(sources[plan.source_index], plan, [plan.split]) for plan in plans]
    metadata = {
        **resolved,
        "source_mode": "session_manifest",
        "split_source_overlap": False,
        "split_contract": "complete source sessions are isolated across train/valid/test",
    }
    return items, metadata


def _prepare_work_items(args: argparse.Namespace) -> tuple[list[tuple[Any, CocaClipPlan, list[str]]], dict]:
    using_manifest = args.source_manifest is not None
    using_legacy = args.video is not None or args.segmentation_json is not None
    if using_manifest == using_legacy:
        raise ValueError(
            "Choose exactly one COCA input mode: --source-manifest, or "
            "--video plus --segmentation-json"
        )
    return _manifest_work_items(args) if using_manifest else _legacy_work_items(args)


def _save_background_montage(
    backgrounds: dict[str, np.ndarray], output_path: Path
) -> None:
    names = list(backgrounds)
    if not names:
        raise ValueError("Cannot create an empty COCA background montage")
    height, width = next(iter(backgrounds.values())).shape[:2]
    columns = min(2, len(names))
    rows = (len(names) + columns - 1) // columns
    canvas = np.zeros((rows * height, columns * width, 3), dtype=np.uint8)
    for index, name in enumerate(names):
        image = backgrounds[name].copy()
        cv2.rectangle(image, (0, 0), (width, 38), (0, 0, 0), -1)
        cv2.putText(
            image,
            name,
            (12, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        row, column = divmod(index, columns)
        canvas[row * height : (row + 1) * height, column * width : (column + 1) * width] = image
    if not cv2.imwrite(str(output_path), canvas):
        raise RuntimeError(f"Cannot write COCA background montage: {output_path}")


def _prepare_source_backgrounds(
    *,
    args: argparse.Namespace,
    work_items: list[tuple[Any, CocaClipPlan, list[str]]],
    background_root: Path,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], list[str]]:
    """正式manifest按完整来源会话预计算背景，避免短clip残留原始动物。"""

    if args.source_manifest is None:
        return {}, [], []
    sources: dict[str, Any] = {}
    for source, _, _ in work_items:
        sources.setdefault(source.name, source)
    backgrounds: dict[str, np.ndarray] = {}
    metadata: list[dict[str, Any]] = []
    output_files: list[str] = []
    for source in sources.values():
        valid_offsets = np.asarray(
            [
                index
                for start, stop in source.valid_ranges
                for index in range(start, stop)
            ],
            dtype=np.int64,
        )
        if valid_offsets.size < 3:
            raise ValueError(f"COCA source {source.name} has fewer than three valid frames")
        sample_count = min(args.background_sample_count, int(valid_offsets.size))
        positions = np.linspace(0, valid_offsets.size - 1, sample_count, dtype=np.int64)
        sampled_offsets = valid_offsets[np.unique(positions)].tolist()
        video_indices = [source.video_start_frame + value for value in sampled_offsets]
        mask_indices = [
            source.segmentation_start_index + value for value in sampled_offsets
        ]
        frames = read_video_frame_indices(source.video, video_indices)
        masks = decode_sbea_segmentation_indices(
            source.segmentation_json, mask_indices
        )
        background = estimate_background(frames, masks)
        path = background_root / f"{source.name}.png"
        if not cv2.imwrite(str(path), background):
            raise RuntimeError(f"Cannot write COCA source background: {path}")
        backgrounds[source.name] = background
        output_files.append(f"diagnostics/backgrounds/{path.name}")
        metadata.append(
            {
                "source_name": source.name,
                "path": str(path),
                "sha256": sha256_file(path),
                "sample_count": len(sampled_offsets),
                "sample_offset_min": int(min(sampled_offsets)),
                "sample_offset_max": int(max(sampled_offsets)),
                "sample_offsets": [int(value) for value in sampled_offsets],
            }
        )
    compatibility = args.output_dir / "estimated_background.png"
    first_background = backgrounds[next(iter(backgrounds))]
    if not cv2.imwrite(str(compatibility), first_background):
        raise RuntimeError("Cannot write compatibility background")
    montage = args.output_dir / "coca_source_backgrounds.jpg"
    _save_background_montage(backgrounds, montage)
    output_files.extend(("estimated_background.png", montage.name))
    return backgrounds, metadata, output_files


def main() -> int:
    args = parse_args()
    if not args.category_name.strip():
        raise ValueError("category-name must be non-empty")
    if args.maximum_trajectory_attempts < 1:
        raise ValueError("maximum-trajectory-attempts must be positive")
    if not 0 <= args.minimum_visible_mask_fraction < 1:
        raise ValueError("minimum-visible-mask-fraction must be in [0,1)")
    if args.background_sample_count < 3:
        raise ValueError("background-sample-count must be at least three")

    # manifest、视频长度、mask结构和内容哈希都先验证；失败时不留下貌似可用的半成品目录。
    work_items, source_metadata = _prepare_work_items(args)
    for relative in ("train", "valid", "test", "annotations", "diagnostics"):
        if (args.output_dir / relative).exists():
            raise FileExistsError(f"Refusing to mix COCA datasets: {args.output_dir / relative}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    annotation_root = args.output_dir / "annotations"
    diagnostic_root = args.output_dir / "diagnostics"
    background_root = diagnostic_root / "backgrounds"
    mask_root = diagnostic_root / "clips"
    annotation_root.mkdir(parents=True)
    background_root.mkdir(parents=True)
    mask_root.mkdir(parents=True)

    source_backgrounds, background_metadata, background_output_files = (
        _prepare_source_backgrounds(
            args=args, work_items=work_items, background_root=background_root
        )
    )
    source_metadata.update(
        {
            "background_mode": (
                "source_session_sampled_masked_median"
                if args.source_manifest is not None
                else "clip_local_masked_median_legacy"
            ),
            "background_sample_count_requested": args.background_sample_count,
            "source_backgrounds": background_metadata,
        }
    )

    datasets = {
        split: empty_dataset(args.category_name) for split in ("train", "valid", "test")
    }
    next_video_id = {split: 1 for split in datasets}
    diagnostics: list[dict[str, Any]] = []
    minimum_source_pixels = None
    minimum_visible_pixels = None
    minimum_visible_fraction = None
    maximum_overlap_pixels = 0
    total_overlap_frames = 0
    maximum_center_jump = 0.0
    maximum_middle_overlap = 0
    preview_clips: dict[str, tuple[list[np.ndarray], np.ndarray]] = {}
    source_animal_count = output_animal_count = height = width = None

    for source, plan, target_splits in work_items:
        frames = read_video_frames(source.video, plan.source_frame_start, plan.length)
        masks = decode_sbea_segmentations(
            source.segmentation_json, plan.mask_frame_start, plan.length
        )
        if source_animal_count is None:
            source_animal_count, height, width = masks.shape[1:]
        elif masks.shape[1:] != (source_animal_count, height, width):
            raise RuntimeError("COCA source mask dimensions/animal count change between clips")
        configured_target = source_metadata.get("animal_count") or args.target_animal_count
        background = source_backgrounds.get(source.name)
        if background is None:
            background = estimate_background(frames, masks)
        clip = None
        trajectory_failures: list[str] = []
        for trajectory_attempt in range(args.maximum_trajectory_attempts):
            # 质数步长保证每次重试获得不同但可复现的角度、弯曲和遮挡顺序。
            attempt_seed = plan.random_seed + trajectory_attempt * 104729
            try:
                candidate = synthesize_coca_clip(
                    frames,
                    masks,
                    background,
                    rng=np.random.default_rng(attempt_seed),
                    target_animal_count=configured_target,
                )
            except RuntimeError as error:
                if "empty visible instance" not in str(error):
                    raise
                trajectory_failures.append(str(error))
                continue
            full_pixels = candidate.full_masks.sum(axis=(2, 3))
            visible_pixels = candidate.visible_masks.sum(axis=(2, 3))
            visible_fractions = visible_pixels / full_pixels
            if float(visible_fractions.min()) < args.minimum_visible_mask_fraction:
                trajectory_failures.append(
                    "COCA visible/full mask fraction below configured minimum: "
                    f"{float(visible_fractions.min()):.9f} < "
                    f"{args.minimum_visible_mask_fraction:.9f}"
                )
                continue
            clip = candidate
            break
        if clip is None:
            raise RuntimeError(
                f"COCA could not keep every instance visible after "
                f"{args.maximum_trajectory_attempts} trajectories: "
                f"{plan.source_name} clip={plan.clip_index}; "
                f"last={trajectory_failures[-1]}"
            )
        if output_animal_count is None:
            output_animal_count = int(clip.visible_masks.shape[1])
        elif clip.visible_masks.shape[1] != output_animal_count:
            raise RuntimeError("COCA target animal count changes between clips")
        if not np.any(clip.overlap_pixels > 0):
            raise RuntimeError(
                f"COCA clip has no synthetic occlusion: {plan.source_name} "
                f"clip={plan.clip_index}"
            )
        prefix = f"{plan.source_name}_clip_{plan.clip_index:04d}"
        if not source_backgrounds:
            background_path = background_root / f"{prefix}.png"
            if not cv2.imwrite(str(background_path), background):
                raise RuntimeError(f"Cannot write COCA background: {background_path}")
            if not (args.output_dir / "estimated_background.png").exists() and not cv2.imwrite(
                str(args.output_dir / "estimated_background.png"), background
            ):
                raise RuntimeError("Cannot write compatibility background")
        np.savez_compressed(
            mask_root / f"{prefix}.npz",
            visible_masks=clip.visible_masks,
            full_masks=clip.full_masks,
            centers_xy=clip.centers_xy,
            overlap_pixels=clip.overlap_pixels,
        )

        source_pixels = masks.sum(axis=(2, 3))
        visible_pixels = clip.visible_masks.sum(axis=(2, 3))
        full_pixels = clip.full_masks.sum(axis=(2, 3))
        visible_fractions = visible_pixels / full_pixels
        jumps = np.linalg.norm(np.diff(clip.centers_xy, axis=0), axis=2)
        middle_overlap = int(clip.overlap_pixels[plan.length // 2])
        clip_diagnostic = {
            "source_name": plan.source_name,
            "split": plan.split,
            "clip_index": plan.clip_index,
            "source_frame_start": plan.source_frame_start,
            "source_frame_stop": plan.source_frame_start + plan.length,
            "mask_frame_start": plan.mask_frame_start,
            "mask_frame_stop": plan.mask_frame_start + plan.length,
            "frame_count": plan.length,
            "trajectory_attempts": len(trajectory_failures) + 1,
            "rejected_trajectory_count": len(trajectory_failures),
            "target_splits": target_splits,
            "source_mask_pixels_min": int(source_pixels.min()),
            "visible_mask_pixels_min": int(visible_pixels.min()),
            "visible_to_full_ratio_min": float(visible_fractions.min()),
            "overlap_frame_count": int((clip.overlap_pixels > 0).sum()),
            "maximum_overlap_pixels": int(clip.overlap_pixels.max()),
            "middle_frame_overlap_pixels": middle_overlap,
            "maximum_center_jump_px": float(jumps.max()),
        }
        diagnostics.append(clip_diagnostic)
        minimum_source_pixels = (
            clip_diagnostic["source_mask_pixels_min"]
            if minimum_source_pixels is None
            else min(minimum_source_pixels, clip_diagnostic["source_mask_pixels_min"])
        )
        minimum_visible_pixels = (
            clip_diagnostic["visible_mask_pixels_min"]
            if minimum_visible_pixels is None
            else min(minimum_visible_pixels, clip_diagnostic["visible_mask_pixels_min"])
        )
        minimum_visible_fraction = (
            clip_diagnostic["visible_to_full_ratio_min"]
            if minimum_visible_fraction is None
            else min(
                minimum_visible_fraction,
                clip_diagnostic["visible_to_full_ratio_min"],
            )
        )
        maximum_overlap_pixels = max(maximum_overlap_pixels, clip_diagnostic["maximum_overlap_pixels"])
        maximum_middle_overlap = max(maximum_middle_overlap, middle_overlap)
        total_overlap_frames += clip_diagnostic["overlap_frame_count"]
        maximum_center_jump = max(maximum_center_jump, clip_diagnostic["maximum_center_jump_px"])

        for split in target_splits:
            if split not in preview_clips:
                preview_clips[split] = (clip.frames, clip.visible_masks)
            video_id = next_video_id[split]
            image_root = args.output_dir / split / "JPEGImages" / f"video_{video_id:04d}"
            image_root.mkdir(parents=True, exist_ok=False)
            for frame_index, frame in enumerate(clip.frames):
                image_path = image_root / f"{frame_index:06d}.jpg"
                if not cv2.imwrite(str(image_path), frame):
                    raise RuntimeError(f"Cannot write COCA frame: {image_path}")
            append_dataset(
                datasets[split], ytvos_annotation(clip, split, video_id, args.category_name)
            )
            next_video_id[split] += 1

    annotation_paths = {
        "train": annotation_root / "instances_train_sub.json",
        "valid": annotation_root / "instances_valid_sub.json",
        "val": annotation_root / "instances_val_sub.json",
        "test": annotation_root / "instances_test_sub.json",
    }
    write_annotation(annotation_paths["train"], datasets["train"])
    write_annotation(annotation_paths["valid"], datasets["valid"])
    write_annotation(annotation_paths["val"], datasets["valid"])
    write_annotation(annotation_paths["test"], datasets["test"])

    lengths = [int(item[1].length) for item in work_items]
    length_distribution = {str(key): value for key, value in sorted(Counter(lengths).items())}
    output_files = list(dict.fromkeys(background_output_files + ["estimated_background.png"])) + [
        f"annotations/{path.name}" for path in annotation_paths.values()
    ]
    visual_outputs = save_coca_previews(args.output_dir, preview_clips)
    output_files.extend(path.name for path in visual_outputs)
    if args.source_manifest is not None:
        resolved_path = args.output_dir / "resolved_source_manifest.json"
        resolved_path.write_text(
            json.dumps(source_metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        output_files.append(resolved_path.name)
    summary = {
        "success": True,
        "algorithm": "continuous_occlusion_copy_and_paste",
        "official_release_blocker": "generate_virtual_VIS.pyd is CPython 3.9 Windows-only",
        **source_metadata,
        "clip_count": len(work_items),
        "generated_frame_count": sum(lengths),
        "frame_count": lengths[0] if len(set(lengths)) == 1 else None,
        "clip_length": lengths[0] if len(set(lengths)) == 1 else None,
        "clip_length_min": min(lengths),
        "clip_length_max": max(lengths),
        "clip_length_distribution": length_distribution,
        "random_seed": args.random_seed,
        "source_animal_count": int(source_animal_count),
        "animal_count": int(output_animal_count),
        "height": int(height),
        "width": int(width),
        "split_video_counts": {
            split: len(dataset["videos"]) for split, dataset in datasets.items()
        },
        "source_mask_pixels_min": int(minimum_source_pixels),
        "visible_mask_pixels_min": int(minimum_visible_pixels),
        "minimum_visible_mask_fraction_configured": args.minimum_visible_mask_fraction,
        "visible_to_full_ratio_min": float(minimum_visible_fraction),
        "overlap_frame_count": total_overlap_frames,
        "maximum_overlap_pixels": maximum_overlap_pixels,
        "middle_frame_overlap_pixels": maximum_middle_overlap,
        "maximum_center_jump_px": maximum_center_jump,
        "maximum_trajectory_attempts": args.maximum_trajectory_attempts,
        "rejected_trajectory_count": int(
            sum(item["rejected_trajectory_count"] for item in diagnostics)
        ),
        "maximum_observed_trajectory_attempts": int(
            max(item["trajectory_attempts"] for item in diagnostics)
        ),
        "clip_diagnostics": diagnostics,
        "annotations": {key: str(path) for key, path in annotation_paths.items()},
        "output_files": output_files,
    }
    if maximum_overlap_pixels <= 0 or minimum_visible_pixels <= 0:
        raise RuntimeError(f"Invalid COCA output: {summary}")
    (args.output_dir / "coca_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
