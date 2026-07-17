#!/usr/bin/env python3
"""Regression for pairwise social features with configurable animal/keypoint counts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.social_features import construct_social_features


def main() -> int:
    rng = np.random.default_rng(20260717)
    frame_count, animal_count, keypoint_count = 37, 3, 5
    increments = rng.normal(0.0, 0.15, (frame_count, animal_count, keypoint_count, 3))
    trajectories = np.cumsum(increments, axis=0)
    trajectories += np.arange(animal_count)[None, :, None, None] * 10.0
    trajectories[:, :, 1] += np.asarray([2.0, 0.5, -0.25])
    selection = np.asarray(
        [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=bool
    )
    common = {
        "fps": 25.0,
        "selection": selection,
        "center_keypoint": 0,
        "scale_keypoint": 1,
        "target_length": 25.0,
        "speed_smoothing_span": 7,
    }
    result = construct_social_features(trajectories, **common)
    expected_pairs = np.asarray([[0, 1], [0, 2], [1, 2]], dtype=np.int64)
    if not np.array_equal(result["animal_pairs"], expected_pairs):
        raise AssertionError(result["animal_pairs"])
    if result["speed"].shape != (frame_count, animal_count, keypoint_count):
        raise AssertionError(result["speed"].shape)
    if result["dist_body"].shape != (frame_count, 3 * keypoint_count):
        raise AssertionError(result["dist_body"].shape)
    selected_feature_count = int(selection.sum()) // 3
    if result["selseg"].shape != (frame_count, 3 * selected_feature_count):
        raise AssertionError(result["selseg"].shape)

    maximum_error = 0.0
    for pair_index, pair in enumerate(expected_pairs):
        two = construct_social_features(trajectories[:, pair], **common)
        distance_slice = slice(pair_index * keypoint_count, (pair_index + 1) * keypoint_count)
        segment_slice = slice(
            pair_index * selected_feature_count,
            (pair_index + 1) * selected_feature_count,
        )
        comparisons = (
            (result["dist_body"][:, distance_slice], two["dist_body"]),
            (result["selseg"][:, segment_slice], two["selseg"]),
            (result["speed"][:, pair], two["speed"]),
            (result["centered_xyz"][:, pair], two["centered_xyz"]),
        )
        for actual, expected in comparisons:
            maximum_error = max(
                maximum_error, float(np.max(np.abs(actual - expected)))
            )
    if maximum_error > 1e-12:
        raise AssertionError(f"Pairwise compatibility error: {maximum_error}")
    if not all(np.isfinite(value).all() for value in result.values()):
        raise AssertionError("Multi-animal features contain non-finite values")
    print(
        json.dumps(
            {
                "success": True,
                "frame_count": frame_count,
                "animal_count": animal_count,
                "keypoint_count": keypoint_count,
                "animal_pairs": expected_pairs.tolist(),
                "maximum_two_animal_compatibility_error": maximum_error,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
