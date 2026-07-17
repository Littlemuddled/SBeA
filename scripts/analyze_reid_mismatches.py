#!/usr/bin/env python3
"""Analyze model/reference ReID disagreements with probability and geometry evidence."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_util


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions-npz", type=Path, required=True)
    parser.add_argument("--reference-csv", type=Path, required=True)
    parser.add_argument("--reconstruction-npz", type=Path, required=True)
    parser.add_argument("--segmentations", type=Path, nargs="*")
    parser.add_argument("--reference-track-order", default="0,1")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--context-frames", type=int, default=2)
    return parser.parse_args()


def read_csv(path: Path, frame_count: int, track_count: int) -> np.ndarray:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    values = np.asarray(rows[1 : frame_count + 1], dtype=object)
    if values.shape != (frame_count, track_count):
        raise RuntimeError(f"Identity CSV shape {values.shape} != {(frame_count, track_count)}")
    return values


def contiguous_runs(indices: np.ndarray) -> list[tuple[int, int]]:
    if indices.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(indices) > 1)
    starts = np.r_[0, breaks + 1]
    stops = np.r_[breaks + 1, indices.size]
    return [(int(indices[start]), int(indices[stop - 1]) + 1) for start, stop in zip(starts, stops)]


def load_segmentations(path: Path) -> list[list[dict | None]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    values = payload.get("annotations", [{}])[0].get("segmentations")
    if not isinstance(values, list):
        raise RuntimeError(f"Invalid segmentation JSON: {path}")
    return values


def bbox_metrics(first: dict, second: dict) -> dict[str, float]:
    first_area = float(mask_util.area(first))
    second_area = float(mask_util.area(second))
    boxes = np.asarray(mask_util.toBbox([first, second]), dtype=np.float64)
    if boxes.shape != (2, 4):
        raise RuntimeError(f"Unexpected RLE bounding boxes: {boxes.shape}")
    left = max(boxes[0, 0], boxes[1, 0])
    top = max(boxes[0, 1], boxes[1, 1])
    right = min(boxes[0, 0] + boxes[0, 2], boxes[1, 0] + boxes[1, 2])
    bottom = min(boxes[0, 1] + boxes[0, 3], boxes[1, 1] + boxes[1, 3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    minimum_box_area = min(boxes[0, 2] * boxes[0, 3], boxes[1, 2] * boxes[1, 3])
    centers = boxes[:, :2] + boxes[:, 2:] / 2
    mean_diagonal = np.linalg.norm(boxes[:, 2:], axis=1).mean()
    return {
        "track0_mask_area": first_area,
        "track1_mask_area": second_area,
        "bbox_intersection_over_smaller": (
            float(intersection / minimum_box_area) if minimum_box_area > 0 else 0.0
        ),
        "bbox_center_distance_over_mean_diagonal": (
            float(np.linalg.norm(centers[0] - centers[1]) / mean_diagonal)
            if mean_diagonal > 0 else 0.0
        ),
    }


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def identity_center_jumps(
    track_centers: np.ndarray,
    identities_by_track: np.ndarray,
    animal_ids: list[str],
) -> np.ndarray:
    frame_count, track_count, coordinate_count = track_centers.shape
    if coordinate_count != 3 or identities_by_track.shape != (frame_count, track_count):
        raise RuntimeError("Identity/track-center shapes are inconsistent")
    identity_centers = np.empty_like(track_centers)
    for frame_index in range(frame_count):
        if set(identities_by_track[frame_index].tolist()) != set(animal_ids):
            raise RuntimeError(f"Non-bijective corrected identity at frame {frame_index}")
        for track_index, identity in enumerate(identities_by_track[frame_index]):
            identity_centers[frame_index, animal_ids.index(str(identity))] = track_centers[
                frame_index, track_index
            ]
    return np.linalg.norm(np.diff(identity_centers, axis=0), axis=2)


def main() -> int:
    args = parse_args()
    if args.context_frames < 0:
        raise ValueError("context-frames must be non-negative")
    with np.load(args.predictions_npz, allow_pickle=True) as predictions:
        probabilities = np.asarray(predictions["probabilities"], dtype=np.float64)
        corrected = np.asarray(predictions["corrected_ids"], dtype=object).astype(str)
        independent = np.asarray(
            predictions["restricted_independent_ids"], dtype=object
        ).astype(str)
        class_names = np.asarray(predictions["class_names"], dtype=object).astype(str).tolist()
        animal_ids = np.asarray(
            predictions["configured_animal_ids"], dtype=object
        ).astype(str).tolist()
    frame_count, track_count, _ = probabilities.shape
    if track_count != len(animal_ids):
        raise RuntimeError("Track and configured identity counts differ")
    order = [int(value) for value in args.reference_track_order.split(",")]
    if sorted(order) != list(range(track_count)):
        raise ValueError(f"Invalid reference track order: {order}")
    reference = read_csv(args.reference_csv, frame_count, track_count)[:, order].astype(str)
    mismatch_mask = np.any(corrected != reference, axis=1)
    mismatch_indices = np.flatnonzero(mismatch_mask)
    runs = contiguous_runs(mismatch_indices)

    with np.load(args.reconstruction_npz, allow_pickle=True) as reconstruction:
        mapping = np.asarray(reconstruction["selected_mapping"], dtype=np.int64)[:frame_count]
        rotated = np.asarray(reconstruction["rotated_coords3d"], dtype=np.float64)[:frame_count]
    if mapping.shape[:1] != (frame_count,) or mapping.shape[2] != track_count:
        raise RuntimeError(f"Mapping shape conflicts with predictions: {mapping.shape}")
    centers3d = rotated.mean(axis=2)
    interanimal_distance = np.linalg.norm(centers3d[:, 0] - centers3d[:, 1], axis=1)
    mapping_changed = np.r_[False, np.any(mapping[1:] != mapping[:-1], axis=(1, 2))]
    model_jumps = identity_center_jumps(centers3d, corrected, animal_ids)
    reference_jumps = identity_center_jumps(centers3d, reference, animal_ids)

    segmentations = (
        [load_segmentations(path) for path in args.segmentations]
        if args.segmentations else []
    )
    if segmentations and len(segmentations) != mapping.shape[1]:
        raise RuntimeError(
            f"Received {len(segmentations)} segmentations for {mapping.shape[1]} cameras"
        )
    class_indices = [class_names.index(animal_id) for animal_id in animal_ids]
    restricted = probabilities[:, :, class_indices]
    records = []
    context_indices: set[int] = set()
    for start, stop in runs:
        context_indices.update(range(max(0, start - args.context_frames), min(frame_count, stop + args.context_frames)))
    for frame_index in sorted(context_indices):
        camera_metrics = []
        for camera_index, values in enumerate(segmentations):
            frame_values = values[frame_index]
            first_index = int(mapping[frame_index, camera_index, 0])
            second_index = int(mapping[frame_index, camera_index, 1])
            first = frame_values[first_index]
            second = frame_values[second_index]
            if first is None or second is None:
                raise RuntimeError(
                    f"Missing mapped RLE at frame {frame_index}, camera {camera_index}"
                )
            camera_metrics.append(bbox_metrics(first, second))
        model_assignment = [animal_ids.index(value) for value in corrected[frame_index]]
        reference_assignment = [animal_ids.index(value) for value in reference[frame_index]]
        model_score = float(np.mean([
            restricted[frame_index, track, identity]
            for track, identity in enumerate(model_assignment)
        ]))
        reference_score = float(np.mean([
            restricted[frame_index, track, identity]
            for track, identity in enumerate(reference_assignment)
        ]))
        records.append({
            "frame": frame_index,
            "is_mismatch": bool(mismatch_mask[frame_index]),
            "independent_ids": independent[frame_index].tolist(),
            "model_corrected_ids": corrected[frame_index].tolist(),
            "reference_ids": reference[frame_index].tolist(),
            "restricted_probabilities": restricted[frame_index].tolist(),
            "model_assignment_mean_probability": model_score,
            "reference_assignment_mean_probability": reference_score,
            "model_minus_reference_probability": model_score - reference_score,
            "interanimal_center_distance_3d": float(interanimal_distance[frame_index]),
            "mapping_changed_from_previous": bool(mapping_changed[frame_index]),
            "camera_mask_geometry": camera_metrics,
            "maximum_bbox_intersection_over_smaller": (
                max(item["bbox_intersection_over_smaller"] for item in camera_metrics)
                if camera_metrics else None
            ),
        })

    run_reports = []
    for start, stop in runs:
        selected = [record for record in records if start <= record["frame"] < stop]
        boundary_jump_indices = [
            index for index in (start - 1, stop - 1) if 0 <= index < frame_count - 1
        ]
        run_reports.append({
            "start": start,
            "stop": stop,
            "length": stop - start,
            "minimum_interanimal_center_distance_3d": float(interanimal_distance[start:stop].min()),
            "mapping_change_frames": [
                int(index) for index in range(start, stop) if mapping_changed[index]
            ],
            "mean_model_minus_reference_probability": float(np.mean([
                record["model_minus_reference_probability"] for record in selected
            ])),
            "maximum_bbox_intersection_over_smaller": (
                max(record["maximum_bbox_intersection_over_smaller"] for record in selected)
                if segmentations else None
            ),
            "model_boundary_jump_sum_3d": float(model_jumps[boundary_jump_indices].sum()),
            "reference_boundary_jump_sum_3d": float(reference_jumps[boundary_jump_indices].sum()),
            "model_minus_reference_boundary_jump_3d": float(
                model_jumps[boundary_jump_indices].sum()
                - reference_jumps[boundary_jump_indices].sum()
            ),
        })

    summary = {
        "success": True,
        "frame_count": frame_count,
        "track_count": track_count,
        "animal_ids": animal_ids,
        "class_names": class_names,
        "reference_track_order": order,
        "mismatched_frame_count": int(mismatch_indices.size),
        "mismatched_frames": mismatch_indices.tolist(),
        "mismatch_runs": run_reports,
        "model_identity_switch_frames": (
            np.flatnonzero(np.any(corrected[1:] != corrected[:-1], axis=1)) + 1
        ).tolist(),
        "reference_identity_switch_frames": (
            np.flatnonzero(np.any(reference[1:] != reference[:-1], axis=1)) + 1
        ).tolist(),
        "model_identity_jump": {
            "mean": float(model_jumps.mean()),
            "p95": float(np.percentile(model_jumps, 95)),
            "maximum": float(model_jumps.max()),
            "sum": float(model_jumps.sum()),
        },
        "reference_identity_jump": {
            "mean": float(reference_jumps.mean()),
            "p95": float(np.percentile(reference_jumps, 95)),
            "maximum": float(reference_jumps.max()),
            "sum": float(reference_jumps.sum()),
        },
        "context_records": records,
        "output_files": [args.output_json.name, args.output_csv.name],
    }
    atomic_json(args.output_json, summary)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    temporary_csv = args.output_csv.with_suffix(args.output_csv.suffix + ".tmp")
    with temporary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "frame", "is_mismatch", "independent_track0", "independent_track1",
            "model_track0", "model_track1", "reference_track0", "reference_track1",
            "p_track0_id0", "p_track0_id1", "p_track1_id0", "p_track1_id1",
            "model_score", "reference_score", "model_minus_reference",
            "interanimal_center_distance_3d", "mapping_changed",
            "maximum_bbox_intersection_over_smaller",
        ])
        for record in records:
            probability = record["restricted_probabilities"]
            writer.writerow([
                record["frame"], int(record["is_mismatch"]), *record["independent_ids"],
                *record["model_corrected_ids"], *record["reference_ids"],
                probability[0][0], probability[0][1], probability[1][0], probability[1][1],
                record["model_assignment_mean_probability"],
                record["reference_assignment_mean_probability"],
                record["model_minus_reference_probability"],
                record["interanimal_center_distance_3d"],
                int(record["mapping_changed_from_previous"]),
                record["maximum_bbox_intersection_over_smaller"],
            ])
    temporary_csv.replace(args.output_csv)
    print(json.dumps({
        "success": True,
        "mismatched_frame_count": int(mismatch_indices.size),
        "mismatch_runs": run_reports,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
