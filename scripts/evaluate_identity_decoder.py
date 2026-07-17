#!/usr/bin/env python3
"""Evaluate temporal identity decoders on saved probabilities and 3D tracks."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.reid import correct_identity_sequence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions-npz", type=Path, required=True)
    parser.add_argument("--reconstruction-npz", type=Path, required=True)
    parser.add_argument("--reference-csv", type=Path)
    parser.add_argument("--reference-track-order", default="0,1")
    parser.add_argument("--motion-scales", default="10,20,50,100")
    parser.add_argument("--motion-weights", default="0.25,0.5,1,2")
    parser.add_argument("--switch-penalties", default="0,0.1,0.5")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def parse_numbers(value: str) -> list[float]:
    values = [float(item) for item in value.split(",") if item.strip()]
    if not values or any(not np.isfinite(item) for item in values):
        raise ValueError(f"Invalid number list: {value!r}")
    return values


def read_reference(path: Path, frame_count: int, track_count: int, order: list[int]) -> np.ndarray:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    values = np.asarray(rows[1 : frame_count + 1], dtype=object).astype(str)
    if values.shape != (frame_count, track_count):
        raise RuntimeError(f"Reference shape {values.shape} != {(frame_count, track_count)}")
    return values[:, order]


def metrics(
    corrected: np.ndarray,
    probabilities: np.ndarray,
    configured_classes: np.ndarray,
    animal_ids: list[str],
    centers: np.ndarray,
    reference: np.ndarray | None,
    forward_fill: np.ndarray | None,
) -> dict:
    frame_count, track_count = corrected.shape
    indices = np.asarray(
        [[animal_ids.index(value) for value in row] for row in corrected], dtype=np.int64
    )
    restricted = probabilities[:, :, configured_classes]
    selected = restricted[
        np.arange(frame_count)[:, None], np.arange(track_count)[None, :], indices
    ]
    identity_centers = np.empty_like(centers)
    for frame_index in range(frame_count):
        for track_index, identity_index in enumerate(indices[frame_index]):
            identity_centers[frame_index, identity_index] = centers[frame_index, track_index]
    jumps = np.linalg.norm(np.diff(identity_centers, axis=0), axis=2)
    result = {
        "switch_frames": (
            np.flatnonzero(np.any(corrected[1:] != corrected[:-1], axis=1)) + 1
        ).tolist(),
        "switch_count": int(np.count_nonzero(np.any(corrected[1:] != corrected[:-1], axis=1))),
        "mean_selected_probability": float(selected.mean()),
        "mean_selected_log_probability": float(np.log(np.clip(selected, 1e-12, 1.0)).mean()),
        "jump_mean": float(jumps.mean()),
        "jump_p95": float(np.percentile(jumps, 95)),
        "jump_maximum": float(jumps.max()),
        "jump_sum": float(jumps.sum()),
    }
    if reference is not None:
        result.update({
            "reference_element_accuracy": float(np.mean(corrected == reference)),
            "reference_frame_accuracy": float(np.mean(np.all(corrected == reference, axis=1))),
            "reference_mismatched_frames": int(
                np.count_nonzero(np.any(corrected != reference, axis=1))
            ),
        })
    if forward_fill is not None:
        result["different_from_forward_fill_frames"] = int(
            np.count_nonzero(np.any(corrected != forward_fill, axis=1))
        )
    return result


def main() -> int:
    args = parse_args()
    with np.load(args.predictions_npz, allow_pickle=True) as payload:
        probabilities = np.asarray(payload["probabilities"], dtype=np.float64)
        class_names = np.asarray(payload["class_names"], dtype=object).astype(str).tolist()
        animal_ids = np.asarray(
            payload["configured_animal_ids"], dtype=object
        ).astype(str).tolist()
    frame_count, track_count, _ = probabilities.shape
    configured_classes = np.asarray(
        [class_names.index(identity) for identity in animal_ids], dtype=np.int64
    )
    with np.load(args.reconstruction_npz, allow_pickle=True) as payload:
        rotated = np.asarray(payload["rotated_coords3d"], dtype=np.float64)[:frame_count]
    centers = rotated.mean(axis=2)
    order = [int(value) for value in args.reference_track_order.split(",")]
    if sorted(order) != list(range(track_count)):
        raise ValueError(f"Invalid reference track order: {order}")
    reference = (
        read_reference(args.reference_csv, frame_count, track_count, order)
        if args.reference_csv else None
    )
    _, forward_fill, _ = correct_identity_sequence(
        probabilities, configured_classes, animal_ids, method="official_forward_fill"
    )
    _, per_frame, _ = correct_identity_sequence(
        probabilities, configured_classes, animal_ids, method="per_frame_assignment"
    )
    results = [
        {
            "method": "official_forward_fill",
            **metrics(
                forward_fill, probabilities, configured_classes, animal_ids,
                centers, reference, forward_fill,
            ),
        },
        {
            "method": "per_frame_assignment",
            **metrics(
                per_frame, probabilities, configured_classes, animal_ids,
                centers, reference, forward_fill,
            ),
        },
    ]
    for scale in parse_numbers(args.motion_scales):
        for weight in parse_numbers(args.motion_weights):
            for penalty in parse_numbers(args.switch_penalties):
                _, corrected, _ = correct_identity_sequence(
                    probabilities,
                    configured_classes,
                    animal_ids,
                    method="temporal_viterbi",
                    track_positions=centers,
                    temporal_motion_scale=scale,
                    temporal_motion_weight=weight,
                    temporal_switch_penalty=penalty,
                )
                results.append({
                    "method": "temporal_viterbi",
                    "temporal_motion_scale": scale,
                    "temporal_motion_weight": weight,
                    "temporal_switch_penalty": penalty,
                    **metrics(
                        corrected, probabilities, configured_classes, animal_ids,
                        centers, reference, forward_fill,
                    ),
                })
    summary = {
        "success": True,
        "frame_count": frame_count,
        "track_count": track_count,
        "animal_ids": animal_ids,
        "reference": str(args.reference_csv) if args.reference_csv else None,
        "reference_track_order": order,
        "results": results,
        "output_files": [args.output.name],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(args.output)
    best_jump = min(results, key=lambda item: item["jump_sum"])
    best_likelihood = max(results, key=lambda item: item["mean_selected_log_probability"])
    forward_switches = results[0]["switch_frames"]
    matching_switch_candidates = sorted(
        [
            item for item in results
            if item["method"] == "temporal_viterbi"
            and item["switch_frames"] == forward_switches
        ],
        key=lambda item: (
            item["different_from_forward_fill_frames"],
            item["jump_sum"],
            -item["mean_selected_log_probability"],
        ),
    )
    two_switch_candidates = sorted(
        [
            item for item in results
            if item["method"] == "temporal_viterbi" and item["switch_count"] == 2
        ],
        key=lambda item: (
            item["different_from_forward_fill_frames"],
            item["jump_sum"],
            -item["mean_selected_log_probability"],
        ),
    )
    print(json.dumps({
        "success": True,
        "evaluated": len(results),
        "forward_fill": results[0],
        "best_jump": best_jump,
        "best_likelihood": best_likelihood,
        "matching_switch_candidate_count": len(matching_switch_candidates),
        "matching_switch_candidates": matching_switch_candidates[:10],
        "two_switch_candidate_count": len(two_switch_candidates),
        "two_switch_candidates": two_switch_candidates[:10],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
