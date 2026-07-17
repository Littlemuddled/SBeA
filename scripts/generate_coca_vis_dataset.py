#!/usr/bin/env python3
"""Generate deterministic multi-clip VisTR data with SBeA-style COCA."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.coca import (decode_sbea_segmentations, estimate_background,
                             read_video_frames, synthesize_coca_clip, ytvos_annotation)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--segmentation-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument(
        "--mask-start-frame", type=int, default=0,
        help="Mask index corresponding to --start-frame in the source video",
    )
    parser.add_argument(
        "--frame-count", type=int, default=9,
        help="Backward-compatible name for the frames in each generated clip",
    )
    parser.add_argument("--clip-count", type=int, default=1)
    parser.add_argument("--clip-stride", type=int)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--category-name", default="mouse")
    return parser.parse_args()


def empty_dataset(category_name: str) -> dict:
    return {
        "videos": [], "annotations": [],
        "categories": [{"id": 1, "name": category_name, "supercategory": "animal"}],
    }


def append_dataset(target: dict, source: dict) -> None:
    target["videos"].extend(source["videos"])
    target["annotations"].extend(source["annotations"])


def split_indices(count: int, validation: float, test: float, seed: int) -> dict[str, list[int]]:
    if count == 1:
        # Retain the original one-clip smoke contract, but report the overlap explicitly.
        return {"train": [0], "valid": [0], "test": [0]}
    if count < 3:
        raise ValueError("clip-count must be one (smoke only) or at least three")
    if validation <= 0 or test <= 0 or validation + test >= 1:
        raise ValueError("validation/test fractions must be positive and sum to less than one")
    valid_count = max(1, int(round(count * validation)))
    test_count = max(1, int(round(count * test)))
    while valid_count + test_count >= count:
        if valid_count >= test_count and valid_count > 1:
            valid_count -= 1
        elif test_count > 1:
            test_count -= 1
        else:
            raise ValueError("Cannot allocate non-empty train/valid/test splits")
    order = np.random.default_rng(seed).permutation(count).tolist()
    return {
        "valid": sorted(order[:valid_count]),
        "test": sorted(order[valid_count : valid_count + test_count]),
        "train": sorted(order[valid_count + test_count :]),
    }


def write_annotation(path: Path, dataset: dict) -> None:
    if not dataset["videos"] or not dataset["annotations"]:
        raise RuntimeError(f"Refusing to write an empty COCA split: {path}")
    path.write_text(json.dumps(dataset, separators=(",", ":")), encoding="utf-8")


def main() -> int:
    args = parse_args()
    clip_length = args.frame_count
    stride = args.clip_stride or clip_length
    if args.start_frame < 0 or args.mask_start_frame < 0 or clip_length < 3:
        raise ValueError("starts must be non-negative and clip length at least three")
    if args.clip_count < 1 or stride < clip_length:
        raise ValueError("clip-count must be positive and clip-stride at least clip length")
    if not args.category_name.strip():
        raise ValueError("category-name must be non-empty")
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

    assignments = split_indices(
        args.clip_count, args.validation_fraction, args.test_fraction, args.random_seed
    )
    clip_to_splits: dict[int, list[str]] = {index: [] for index in range(args.clip_count)}
    for split, indices in assignments.items():
        for index in indices:
            clip_to_splits[index].append(split)
    datasets = {split: empty_dataset(args.category_name) for split in ("train", "valid", "test")}
    next_video_id = {split: 1 for split in datasets}
    diagnostics = []
    minimum_source_pixels = None
    minimum_visible_pixels = None
    maximum_overlap_pixels = 0
    total_overlap_frames = 0
    maximum_center_jump = 0.0
    maximum_middle_overlap = 0
    animal_count = height = width = None

    for clip_index in range(args.clip_count):
        offset = clip_index * stride
        source_start = args.start_frame + offset
        mask_start = args.mask_start_frame + offset
        frames = read_video_frames(args.video, source_start, clip_length)
        masks = decode_sbea_segmentations(
            args.segmentation_json, mask_start, clip_length
        )
        if animal_count is None:
            animal_count, height, width = masks.shape[1:]
        elif masks.shape[1:] != (animal_count, height, width):
            raise RuntimeError("COCA source mask dimensions/animal count change between clips")
        background = estimate_background(frames, masks)
        clip_rng = np.random.default_rng(args.random_seed + clip_index * 1009)
        clip = synthesize_coca_clip(frames, masks, background, rng=clip_rng)
        background_path = background_root / f"clip_{clip_index:04d}.png"
        if not cv2.imwrite(str(background_path), background):
            raise RuntimeError(f"Cannot write COCA background: {background_path}")
        if clip_index == 0 and not cv2.imwrite(
            str(args.output_dir / "estimated_background.png"), background
        ):
            raise RuntimeError("Cannot write compatibility background")
        np.savez_compressed(
            mask_root / f"clip_{clip_index:04d}.npz",
            visible_masks=clip.visible_masks, full_masks=clip.full_masks,
            centers_xy=clip.centers_xy, overlap_pixels=clip.overlap_pixels,
        )

        source_pixels = masks.sum(axis=(2, 3))
        visible_pixels = clip.visible_masks.sum(axis=(2, 3))
        jumps = np.linalg.norm(np.diff(clip.centers_xy, axis=0), axis=2)
        middle_overlap = int(clip.overlap_pixels[clip_length // 2])
        clip_diagnostic = {
            "clip_index": clip_index, "source_frame_start": source_start,
            "source_frame_stop": source_start + clip_length,
            "mask_frame_start": mask_start, "mask_frame_stop": mask_start + clip_length,
            "splits": clip_to_splits[clip_index],
            "source_mask_pixels_min": int(source_pixels.min()),
            "visible_mask_pixels_min": int(visible_pixels.min()),
            "overlap_frame_count": int((clip.overlap_pixels > 0).sum()),
            "maximum_overlap_pixels": int(clip.overlap_pixels.max()),
            "middle_frame_overlap_pixels": middle_overlap,
            "maximum_center_jump_px": float(jumps.max()),
        }
        diagnostics.append(clip_diagnostic)
        minimum_source_pixels = (
            clip_diagnostic["source_mask_pixels_min"] if minimum_source_pixels is None
            else min(minimum_source_pixels, clip_diagnostic["source_mask_pixels_min"])
        )
        minimum_visible_pixels = (
            clip_diagnostic["visible_mask_pixels_min"] if minimum_visible_pixels is None
            else min(minimum_visible_pixels, clip_diagnostic["visible_mask_pixels_min"])
        )
        maximum_overlap_pixels = max(maximum_overlap_pixels, clip_diagnostic["maximum_overlap_pixels"])
        maximum_middle_overlap = max(maximum_middle_overlap, middle_overlap)
        total_overlap_frames += clip_diagnostic["overlap_frame_count"]
        maximum_center_jump = max(maximum_center_jump, clip_diagnostic["maximum_center_jump_px"])

        for split in clip_to_splits[clip_index]:
            video_id = next_video_id[split]
            image_root = args.output_dir / split / "JPEGImages" / f"video_{video_id:04d}"
            image_root.mkdir(parents=True, exist_ok=False)
            for frame_index, frame in enumerate(clip.frames):
                path = image_root / f"{frame_index:06d}.jpg"
                if not cv2.imwrite(str(path), frame):
                    raise RuntimeError(f"Cannot write COCA frame: {path}")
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

    source_span = (args.clip_count - 1) * stride + clip_length
    split_overlap = args.clip_count == 1
    summary = {
        "success": True, "algorithm": "continuous_occlusion_copy_and_paste",
        "official_release_blocker": "generate_virtual_VIS.pyd is CPython 3.9 Windows-only",
        "video": str(args.video), "segmentation_json": str(args.segmentation_json),
        "source_frame_start": args.start_frame,
        "source_frame_stop": args.start_frame + source_span,
        "mask_frame_start": args.mask_start_frame,
        "mask_frame_stop": args.mask_start_frame + source_span,
        "source_frame_count": source_span, "frame_count": clip_length,
        "clip_length": clip_length, "clip_count": args.clip_count, "clip_stride": stride,
        "random_seed": args.random_seed, "animal_count": int(animal_count),
        "height": int(height), "width": int(width),
        "split_clip_indices": assignments,
        "split_video_counts": {split: len(dataset["videos"]) for split, dataset in datasets.items()},
        "split_source_overlap": split_overlap,
        "split_contract": (
            "single-clip smoke duplicates source across splits"
            if split_overlap else "source intervals are disjoint across all splits"
        ),
        "source_mask_pixels_min": int(minimum_source_pixels),
        "visible_mask_pixels_min": int(minimum_visible_pixels),
        "overlap_frame_count": total_overlap_frames,
        "maximum_overlap_pixels": maximum_overlap_pixels,
        "middle_frame_overlap_pixels": maximum_middle_overlap,
        "maximum_center_jump_px": maximum_center_jump,
        "clip_diagnostics": diagnostics,
        "annotations": {key: str(path) for key, path in annotation_paths.items()},
        "output_files": ["estimated_background.png"] + [
            f"annotations/{path.name}" for path in annotation_paths.values()
        ],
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
