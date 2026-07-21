#!/usr/bin/env python3
"""独立验收公开论文规模Python COCA数据，不信任生成器自己的success字段。"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pycocotools import mask as mask_util


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--author-dataset-root", type=Path, required=True)
    return parser.parse_args()


def _load(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing non-empty JSON: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be a mapping: {path}")
    return payload


def _annotation_path(root: Path, split: str) -> Path:
    return root / "annotations" / f"instances_{split}_sub.json"


def _encoded_rle(rle: dict[str, Any]) -> dict[str, Any]:
    encoded = dict(rle)
    if isinstance(encoded.get("counts"), str):
        encoded["counts"] = encoded["counts"].encode("ascii")
    return encoded


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _audit_split(
    *, dataset_root: Path, split: str, generated: dict[str, Any], author: dict[str, Any]
) -> dict[str, Any]:
    videos = generated.get("videos")
    annotations = generated.get("annotations")
    if not isinstance(videos, list) or not videos:
        raise ValueError(f"Generated COCA {split} has no videos")
    if not isinstance(annotations, list) or not annotations:
        raise ValueError(f"Generated COCA {split} has no annotations")
    author_lengths = Counter(int(video["length"]) for video in author["videos"])
    generated_lengths = Counter(int(video["length"]) for video in videos)
    if generated_lengths != author_lengths:
        raise AssertionError(
            f"COCA {split} length distribution differs from author: "
            f"{generated_lengths} != {author_lengths}"
        )
    if len(videos) != len(author["videos"]):
        raise AssertionError(f"COCA {split} clip count differs from author")
    if len(annotations) != 2 * len(videos):
        raise AssertionError(f"COCA {split} must contain exactly two annotations per clip")

    videos_by_id = {int(video["id"]): video for video in videos}
    if len(videos_by_id) != len(videos):
        raise AssertionError(f"COCA {split} video IDs are duplicated")
    annotations_by_video: dict[int, list[dict[str, Any]]] = defaultdict(list)
    minimum_mask_area = float("inf")
    rle_count = 0
    for annotation in annotations:
        video_id = int(annotation["video_id"])
        if video_id not in videos_by_id:
            raise AssertionError(f"COCA {split} annotation references unknown video {video_id}")
        segmentations = annotation.get("segmentations")
        length = int(videos_by_id[video_id]["length"])
        if not isinstance(segmentations, list) or len(segmentations) != length:
            raise AssertionError(f"COCA {split} segmentation length mismatch for {video_id}")
        areas = annotation.get("areas")
        boxes = annotation.get("bboxes")
        if not isinstance(areas, list) or len(areas) != length:
            raise AssertionError(f"COCA {split} area length mismatch for {video_id}")
        if not isinstance(boxes, list) or len(boxes) != length:
            raise AssertionError(f"COCA {split} bbox length mismatch for {video_id}")
        for frame_index, rle in enumerate(segmentations):
            if not isinstance(rle, dict):
                raise AssertionError(f"COCA {split} contains null/non-RLE segmentation")
            encoded = _encoded_rle(rle)
            area = float(mask_util.area(encoded))
            if not np.isfinite(area) or area <= 0:
                raise AssertionError(f"COCA {split} contains empty/non-finite RLE")
            declared_area = float(areas[frame_index])
            box = np.asarray(boxes[frame_index], dtype=np.float64)
            if not np.isclose(area, declared_area, rtol=0, atol=1e-9):
                raise AssertionError(f"COCA {split} RLE area differs from declared area")
            if box.shape != (4,) or not np.isfinite(box).all() or np.any(box[2:] <= 0):
                raise AssertionError(f"COCA {split} contains invalid bbox")
            expected_box = np.asarray(mask_util.toBbox(encoded), dtype=np.float64)
            if not np.allclose(box, expected_box, rtol=0, atol=1e-9):
                raise AssertionError(f"COCA {split} bbox differs from RLE geometry")
            minimum_mask_area = min(minimum_mask_area, area)
            rle_count += 1
        annotations_by_video[video_id].append(annotation)
    if any(len(values) != 2 for values in annotations_by_video.values()):
        raise AssertionError(f"COCA {split} per-video animal count is not two")

    image_root = dataset_root / split / "JPEGImages"
    expected_images: list[tuple[Path, tuple[int, int]]] = []
    for video in videos:
        names = video.get("file_names")
        if not isinstance(names, list) or len(names) != int(video["length"]):
            raise AssertionError(f"COCA {split} file_names length mismatch")
        expected_shape = (int(video["height"]), int(video["width"]))
        expected_images.extend(
            (image_root / str(name), expected_shape) for name in names
        )
    expected_paths = [item[0] for item in expected_images]
    if len(set(expected_paths)) != len(expected_paths):
        raise AssertionError(f"COCA {split} repeats an output image path")
    for path in expected_paths:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"COCA {split} image missing or empty: {path}")
    inventory = sorted(image_root.rglob("*.jpg"))
    if set(inventory) != set(expected_paths):
        raise AssertionError(f"COCA {split} image inventory has missing or stale JPEG files")
    # 最终验收逐张解码，而不是只抽样检查文件存在。坏JPEG不能进入后续训练。
    decoded_shapes: Counter[tuple[int, int, int]] = Counter()
    for path, expected_shape in expected_images:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise RuntimeError(f"COCA {split} JPEG cannot be decoded: {path}")
        if image.shape[:2] != expected_shape:
            raise RuntimeError(
                f"COCA {split} JPEG shape mismatch: {path} "
                f"{image.shape[:2]} != {expected_shape}"
            )
        decoded_shapes[tuple(int(value) for value in image.shape)] += 1
    return {
        "clip_count": len(videos),
        "frame_count": len(expected_paths),
        "decoded_image_count": len(expected_paths),
        "annotation_count": len(annotations),
        "rle_count": rle_count,
        "minimum_mask_area": minimum_mask_area,
        "clip_length_distribution": {
            str(key): value for key, value in sorted(generated_lengths.items())
        },
        "decoded_image_shapes": {
            "x".join(str(value) for value in key): count
            for key, count in sorted(decoded_shapes.items())
        },
    }


def _audit_clip_diagnostics(
    *,
    dataset_root: Path,
    summary: dict[str, Any],
    generated_by_split: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """独立重算NPZ遮挡关系，并逐像素核对YTVOS RLE。"""

    diagnostics = summary["clip_diagnostics"]
    clip_root = dataset_root / "diagnostics" / "clips"
    inventory = sorted(clip_root.glob("*.npz"))
    if len(inventory) != len(diagnostics):
        raise AssertionError("COCA diagnostic NPZ inventory is incomplete or stale")

    annotations_by_split: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for split, payload in generated_by_split.items():
        grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for annotation in payload["annotations"]:
            grouped[int(annotation["video_id"])].append(annotation)
        for values in grouped.values():
            values.sort(key=lambda item: int(item["id"]))
        annotations_by_split[split] = grouped

    next_video_id = {split: 1 for split in generated_by_split}
    seen_paths: set[Path] = set()
    minimum_visible = float("inf")
    minimum_full = float("inf")
    minimum_visible_fraction = float("inf")
    maximum_overlap = 0
    total_overlap_frames = 0
    maximum_middle_overlap = 0
    maximum_center_jump = 0.0
    rle_mask_comparison_count = 0

    for diagnostic in diagnostics:
        source_name = str(diagnostic["source_name"])
        clip_index = int(diagnostic["clip_index"])
        path = clip_root / f"{source_name}_clip_{clip_index:04d}.npz"
        if path in seen_paths or not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing/duplicated COCA diagnostic NPZ: {path}")
        seen_paths.add(path)
        with np.load(path, allow_pickle=False) as archive:
            required = {"visible_masks", "full_masks", "centers_xy", "overlap_pixels"}
            if not required.issubset(archive.files):
                raise ValueError(f"COCA diagnostic NPZ lacks arrays: {path}")
            visible = np.asarray(archive["visible_masks"], dtype=bool)
            full = np.asarray(archive["full_masks"], dtype=bool)
            centers = np.asarray(archive["centers_xy"], dtype=np.float64)
            overlap = np.asarray(archive["overlap_pixels"], dtype=np.int64)

        length = int(diagnostic["frame_count"])
        if visible.shape != full.shape or visible.ndim != 4:
            raise ValueError(f"COCA visible/full mask shape mismatch: {path}")
        if visible.shape[:2] != (length, 2):
            raise ValueError(f"COCA diagnostic frame/animal shape mismatch: {path}")
        if centers.shape != (length, 2, 2) or not np.isfinite(centers).all():
            raise ValueError(f"COCA diagnostic centers are invalid: {path}")
        if overlap.shape != (length,):
            raise ValueError(f"COCA diagnostic overlap shape mismatch: {path}")
        if np.any(visible & ~full):
            raise AssertionError(f"COCA visible mask extends outside full mask: {path}")
        if np.any(visible.sum(axis=1) > 1):
            raise AssertionError(f"COCA visible masks overlap after paste order: {path}")
        if not np.array_equal(visible.any(axis=1), full.any(axis=1)):
            raise AssertionError(f"COCA visible masks do not cover full-mask union: {path}")
        visible_pixels = visible.sum(axis=(2, 3))
        full_pixels = full.sum(axis=(2, 3))
        if np.any(visible_pixels <= 0) or np.any(full_pixels <= 0):
            raise AssertionError(f"COCA diagnostic contains empty animal mask: {path}")
        recomputed_overlap = (full.sum(axis=1) > 1).sum(axis=(1, 2)).astype(np.int64)
        if not np.array_equal(overlap, recomputed_overlap):
            raise AssertionError(f"COCA overlap_pixels differs from full masks: {path}")
        if not np.any(overlap > 0):
            raise AssertionError(f"COCA clip has no independently verified occlusion: {path}")
        jumps = np.linalg.norm(np.diff(centers, axis=0), axis=2)
        center_jump = float(jumps.max()) if jumps.size else 0.0
        middle_overlap = int(overlap[length // 2])
        visible_fractions = visible_pixels / full_pixels

        expected_values = {
            "visible_mask_pixels_min": int(visible_pixels.min()),
            "overlap_frame_count": int((overlap > 0).sum()),
            "maximum_overlap_pixels": int(overlap.max()),
            "middle_frame_overlap_pixels": middle_overlap,
        }
        for key, measured in expected_values.items():
            if int(diagnostic[key]) != measured:
                raise AssertionError(f"COCA diagnostic summary differs for {key}: {path}")
        if not np.isclose(
            float(diagnostic["maximum_center_jump_px"]), center_jump, rtol=0, atol=1e-9
        ):
            raise AssertionError(f"COCA diagnostic center jump differs: {path}")
        if not np.isclose(
            float(diagnostic["visible_to_full_ratio_min"]),
            float(visible_fractions.min()),
            rtol=0,
            atol=1e-12,
        ):
            raise AssertionError(f"COCA diagnostic visible/full ratio differs: {path}")

        target_splits = diagnostic.get("target_splits")
        if not isinstance(target_splits, list) or not target_splits:
            raise ValueError(f"COCA diagnostic target_splits is invalid: {path}")
        for split in target_splits:
            if split not in annotations_by_split:
                raise ValueError(f"Unknown COCA diagnostic split {split}: {path}")
            video_id = next_video_id[split]
            annotations = annotations_by_split[split].get(video_id)
            if annotations is None or len(annotations) != 2:
                raise AssertionError(
                    f"COCA diagnostic cannot map split/video {split}/{video_id}: {path}"
                )
            for animal, annotation in enumerate(annotations):
                for frame_index, rle in enumerate(annotation["segmentations"]):
                    decoded = np.asarray(
                        mask_util.decode(_encoded_rle(rle)), dtype=bool
                    )
                    if not np.array_equal(decoded, visible[frame_index, animal]):
                        raise AssertionError(
                            f"COCA RLE differs from diagnostic visible mask: "
                            f"{split}/{video_id}/{animal}/{frame_index}"
                        )
                    rle_mask_comparison_count += 1
            next_video_id[split] += 1

        minimum_visible = min(minimum_visible, int(visible_pixels.min()))
        minimum_full = min(minimum_full, int(full_pixels.min()))
        minimum_visible_fraction = min(
            minimum_visible_fraction, float(visible_fractions.min())
        )
        maximum_overlap = max(maximum_overlap, int(overlap.max()))
        total_overlap_frames += int((overlap > 0).sum())
        maximum_middle_overlap = max(maximum_middle_overlap, middle_overlap)
        maximum_center_jump = max(maximum_center_jump, center_jump)

    if set(inventory) != seen_paths:
        raise AssertionError("COCA diagnostic NPZ inventory contains stale files")
    for split, payload in generated_by_split.items():
        if next_video_id[split] - 1 != len(payload["videos"]):
            raise AssertionError(f"COCA diagnostic mapping did not consume all {split} videos")
    aggregate_checks = {
        "visible_mask_pixels_min": int(minimum_visible),
        "overlap_frame_count": total_overlap_frames,
        "maximum_overlap_pixels": maximum_overlap,
        "middle_frame_overlap_pixels": maximum_middle_overlap,
    }
    for key, measured in aggregate_checks.items():
        if int(summary[key]) != measured:
            raise AssertionError(f"COCA aggregate summary differs for {key}")
    if not np.isclose(
        float(summary["maximum_center_jump_px"]),
        maximum_center_jump,
        rtol=0,
        atol=1e-9,
    ):
        raise AssertionError("COCA aggregate maximum center jump differs")
    if not np.isclose(
        float(summary["visible_to_full_ratio_min"]),
        minimum_visible_fraction,
        rtol=0,
        atol=1e-12,
    ):
        raise AssertionError("COCA aggregate minimum visible/full ratio differs")
    configured_fraction = float(summary["minimum_visible_mask_fraction_configured"])
    if configured_fraction < 0.05 or minimum_visible_fraction < configured_fraction:
        raise AssertionError(
            "COCA visible/full ratio does not satisfy the formal public threshold"
        )
    return {
        "clip_npz_count": len(seen_paths),
        "minimum_visible_mask_pixels": int(minimum_visible),
        "minimum_full_mask_pixels": int(minimum_full),
        "minimum_visible_to_full_ratio": minimum_visible_fraction,
        "configured_minimum_visible_to_full_ratio": configured_fraction,
        "overlap_frame_count": total_overlap_frames,
        "maximum_overlap_pixels": maximum_overlap,
        "maximum_middle_overlap_pixels": maximum_middle_overlap,
        "maximum_center_jump_px": maximum_center_jump,
        "rle_mask_pixel_comparison_count": rle_mask_comparison_count,
    }


def main() -> int:
    args = parse_args()
    root = args.dataset_root.resolve()
    author_root = args.author_dataset_root.resolve()
    summary = _load(root / "coca_summary.json")
    if summary.get("success") is not True or summary.get("source_mode") != "session_manifest":
        raise RuntimeError("Formal COCA summary is not a successful session-manifest run")
    if summary.get("background_mode") != "source_session_sampled_masked_median":
        raise RuntimeError(
            "Formal COCA must use full-source sampled backgrounds, not short-clip backgrounds"
        )
    if int(summary.get("background_sample_count_requested", 0)) < 120:
        raise RuntimeError("Formal COCA background sample count is below 120")
    if summary.get("split_session_overlap") is not False:
        raise RuntimeError("Formal COCA summary reports source-session leakage")
    if summary.get("source_animal_count") != 2 or summary.get("animal_count") != 2:
        raise RuntimeError("Public COCA source/target animal count must both equal two")
    if summary.get("clip_count") != 2040 or summary.get("generated_frame_count") != 33718:
        raise RuntimeError("Public COCA total clip/frame count does not match author data")
    diagnostics = summary.get("clip_diagnostics")
    if not isinstance(diagnostics, list) or len(diagnostics) != 2040:
        raise RuntimeError("Public COCA clip diagnostics are incomplete")
    if any(
        int(item.get("overlap_frame_count", 0)) < 1
        or int(item.get("visible_mask_pixels_min", 0)) < 1
        or int(item.get("source_mask_pixels_min", 0)) < 1
        or not 1 <= int(item.get("trajectory_attempts", 0)) <= 16
        or float(item.get("visible_to_full_ratio_min", 0.0)) < 0.05
        for item in diagnostics
    ):
        raise RuntimeError(
            "At least one COCA clip lacks masks/occlusion or violates trajectory attempts"
        )

    split_reports = {}
    generated_by_split = {}
    file_names = {"train": "train", "valid": "valid", "test": "test"}
    for split, annotation_name in file_names.items():
        generated = _load(_annotation_path(root, annotation_name))
        author = _load(_annotation_path(author_root, annotation_name))
        generated_by_split[split] = generated
        split_reports[split] = _audit_split(
            dataset_root=root, split=split, generated=generated, author=author
        )

    diagnostic_report = _audit_clip_diagnostics(
        dataset_root=root,
        summary=summary,
        generated_by_split=generated_by_split,
    )

    resolved = _load(root / "resolved_source_manifest.json")
    if resolved.get("source_count") != 4 or resolved.get("split_session_overlap") is not False:
        raise RuntimeError("Resolved COCA source manifest has wrong source/split contract")
    for source in resolved.get("sources", []):
        for key in ("video_sha256", "segmentation_sha256"):
            value = source.get(key)
            if not isinstance(value, str) or len(value) != 64:
                raise RuntimeError(f"Resolved COCA source lost {key}")

    background_reports = summary.get("source_backgrounds")
    if not isinstance(background_reports, list) or len(background_reports) != 4:
        raise RuntimeError("Formal public COCA must contain four source backgrounds")
    background_shapes = []
    background_paths: set[Path] = set()
    for item in background_reports:
        path = Path(str(item.get("path", ""))).resolve()
        try:
            path.relative_to(root)
        except ValueError as error:
            raise RuntimeError(f"COCA background escapes dataset root: {path}") from error
        if path in background_paths or not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"COCA source background is missing or duplicated: {path}")
        background_paths.add(path)
        if _sha256(path) != item.get("sha256"):
            raise RuntimeError(f"COCA source background SHA-256 mismatch: {path}")
        if int(item.get("sample_count", 0)) < 120:
            raise RuntimeError(f"COCA source background uses too few frames: {path}")
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None or image.size == 0 or float(image.std()) <= 1:
            raise RuntimeError(f"COCA source background is blank or undecodable: {path}")
        background_shapes.append(list(image.shape))

    montage_path = root / "coca_split_preview.jpg"
    montage = cv2.imread(str(montage_path), cv2.IMREAD_COLOR)
    if montage is None or montage.size == 0 or float(montage.std()) <= 1:
        raise RuntimeError("COCA split preview is missing, blank, or undecodable")
    video_path = root / "coca_train_clip_preview.mp4"
    capture = cv2.VideoCapture(str(video_path))
    preview_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) if capture.isOpened() else 0
    ok, preview_frame = capture.read() if capture.isOpened() else (False, None)
    capture.release()
    if preview_frames < 15 or not ok or preview_frame is None:
        raise RuntimeError("COCA train preview video is missing or undecodable")
    background_montage_path = root / "coca_source_backgrounds.jpg"
    background_montage = cv2.imread(str(background_montage_path), cv2.IMREAD_COLOR)
    if (
        background_montage is None
        or background_montage.size == 0
        or float(background_montage.std()) <= 1
    ):
        raise RuntimeError("COCA source background montage is missing or blank")

    validation = {
        "success": True,
        "dataset_root": str(root),
        "author_dataset_root": str(author_root),
        "source_mode": summary["source_mode"],
        "source_count": resolved["source_count"],
        "source_animal_count": summary["source_animal_count"],
        "target_animal_count": summary["animal_count"],
        "clip_count": summary["clip_count"],
        "generated_frame_count": summary["generated_frame_count"],
        "split_session_overlap": summary["split_session_overlap"],
        "minimum_visible_mask_pixels": summary["visible_mask_pixels_min"],
        "maximum_overlap_pixels": summary["maximum_overlap_pixels"],
        "rejected_trajectory_count": summary["rejected_trajectory_count"],
        "maximum_observed_trajectory_attempts": summary[
            "maximum_observed_trajectory_attempts"
        ],
        "split_reports": split_reports,
        "diagnostic_report": diagnostic_report,
        "background_report": {
            "mode": summary["background_mode"],
            "requested_sample_count": summary["background_sample_count_requested"],
            "source_count": len(background_reports),
            "background_shapes": background_shapes,
            "montage": str(background_montage_path),
            "montage_shape": list(background_montage.shape),
            "montage_pixel_std": float(background_montage.std()),
        },
        "visuals": {
            "montage": str(montage_path),
            "montage_shape": list(montage.shape),
            "montage_pixel_std": float(montage.std()),
            "video": str(video_path),
            "video_frames": preview_frames,
        },
    }
    output = root / "validation_summary.json"
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(output)
    print(json.dumps(validation, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
