#!/usr/bin/env python3
"""Validate real-data auto/beam matching against a saved exhaustive reconstruction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-npz", type=Path, required=True)
    parser.add_argument("--auto-npz", type=Path, required=True)
    parser.add_argument("--auto-summary", type=Path, required=True)
    parser.add_argument("--beam-npz", type=Path, required=True)
    parser.add_argument("--beam-summary", type=Path, required=True)
    return parser.parse_args()


def compare_arrays(reference: np.lib.npyio.NpzFile, candidate: np.lib.npyio.NpzFile) -> dict[str, float]:
    names = (
        "raw_coords3d", "rotated_coords3d", "identity_coords3d",
        "reprojection_errors",
        "ground_rotation", "ground_translation", "ground_normal",
    )
    differences = {}
    for name in names:
        first = np.asarray(reference[name], dtype=np.float64)
        second = np.asarray(candidate[name], dtype=np.float64)
        if first.shape != second.shape:
            raise AssertionError(f"{name} shape mismatch: {first.shape} != {second.shape}")
        if not np.array_equal(np.isnan(first), np.isnan(second)):
            raise AssertionError(f"{name} NaN mask changed")
        differences[name] = float(np.nanmax(np.abs(first - second)))
    if not np.array_equal(reference["selected_mapping"], candidate["selected_mapping"]):
        raise AssertionError("selected_mapping changed")
    aliases = {
        "selected_reprojection_errors": "reprojection_errors",
        "linear_raw_coords3d": "raw_coords3d",
        "linear_reprojection_errors": "reprojection_errors",
    }
    for candidate_name, reference_name in aliases.items():
        first = np.asarray(reference[reference_name], dtype=np.float64)
        second = np.asarray(candidate[candidate_name], dtype=np.float64)
        if first.shape != second.shape or not np.array_equal(
            np.isnan(first), np.isnan(second)
        ):
            raise AssertionError(f"Legacy alias changed: {candidate_name}")
        differences[candidate_name] = float(np.nanmax(np.abs(first - second)))
    return differences


def read_summary(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    args = parse_args()
    with np.load(args.reference_npz, allow_pickle=True) as reference, np.load(
        args.auto_npz, allow_pickle=True
    ) as auto, np.load(args.beam_npz, allow_pickle=True) as beam:
        auto_differences = compare_arrays(reference, auto)
        beam_differences = compare_arrays(reference, beam)
        exhaustive_scores_difference = float(
            np.nanmax(
                np.abs(
                    np.asarray(reference["candidate_mean_errors"], dtype=np.float64)
                    - np.asarray(auto["candidate_mean_errors"], dtype=np.float64)
                )
            )
        )
        beam_evaluated = np.asarray(
            beam["evaluated_cross_view_candidate_counts"], dtype=np.int64
        )
    maximum_auto = max(auto_differences.values())
    maximum_beam = max(beam_differences.values())
    if maximum_auto > 1e-12 or exhaustive_scores_difference > 1e-12:
        raise AssertionError((auto_differences, exhaustive_scores_difference))
    if maximum_beam > 1e-12:
        raise AssertionError(beam_differences)

    auto_summary = read_summary(args.auto_summary)
    beam_summary = read_summary(args.beam_summary)
    if auto_summary.get("cross_view_matching_mode_resolved") != "exhaustive":
        raise AssertionError(auto_summary)
    if beam_summary.get("cross_view_matching_mode_resolved") != "beam":
        raise AssertionError(beam_summary)
    exhaustive_count = int(auto_summary["cross_view_exhaustive_candidate_count_per_frame"])
    if not np.all(beam_evaluated < exhaustive_count):
        raise AssertionError((beam_evaluated.tolist(), exhaustive_count))
    result = {
        "success": True,
        "frame_count": int(beam_evaluated.size),
        "exhaustive_candidate_count_per_frame": exhaustive_count,
        "beam_evaluated_candidate_count_per_frame": int(beam_evaluated[0]),
        "candidate_reduction_factor": exhaustive_count / float(beam_evaluated[0]),
        "auto_maximum_absolute_difference": maximum_auto,
        "auto_candidate_score_maximum_absolute_difference": exhaustive_scores_difference,
        "beam_maximum_absolute_difference": maximum_beam,
        "selected_mapping_equal": True,
    }
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
