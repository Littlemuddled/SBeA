#!/usr/bin/env python3
"""Deterministic tests for released and geometry-aware identity correction."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.reid import correct_identity_sequence


def probabilities_from_assignments(assignments: list[list[int]], confidence: float = 0.99) -> np.ndarray:
    values = np.empty((len(assignments), len(assignments[0]), len(assignments[0])), dtype=float)
    other = (1.0 - confidence) / (values.shape[2] - 1)
    values.fill(other)
    for frame, row in enumerate(assignments):
        for track, identity in enumerate(row):
            values[frame, track, identity] = confidence
    return values


def main() -> int:
    animal_ids = ["A", "B"]
    configured = np.asarray([0, 1])

    released_probabilities = probabilities_from_assignments(
        [[0, 1], [0, 0], [1, 0], [1, 1]]
    )
    _, released, _ = correct_identity_sequence(
        released_probabilities, configured, animal_ids, method="official_forward_fill"
    )
    expected_released = np.asarray([["A", "B"], ["A", "B"], ["B", "A"], ["B", "A"]])
    if not np.array_equal(released, expected_released):
        raise AssertionError(f"Released forward-fill semantics changed: {released}")

    brief_assignments = [[0, 1]] * 4 + [[1, 0]] * 2 + [[0, 1]] * 4
    brief_probabilities = probabilities_from_assignments(brief_assignments)
    stable_positions = np.repeat(np.asarray([[[0.0], [10.0]]]), len(brief_assignments), axis=0)
    _, brief_corrected, _ = correct_identity_sequence(
        brief_probabilities,
        configured,
        animal_ids,
        method="temporal_viterbi",
        track_positions=stable_positions,
        temporal_motion_scale=1.0,
        temporal_motion_weight=1.0,
    )
    expected_stable = np.asarray([["A", "B"]] * len(brief_assignments))
    if not np.array_equal(brief_corrected, expected_stable):
        raise AssertionError(f"Brief classifier swap was not suppressed: {brief_corrected}")

    physical_assignments = [[0, 1]] * 3 + [[1, 0]] * 3
    physical_probabilities = probabilities_from_assignments(physical_assignments, confidence=0.8)
    swapped_tracks = np.asarray([
        [[0.0], [10.0]], [[1.0], [9.0]], [[2.0], [8.0]],
        [[7.0], [3.0]], [[6.0], [4.0]], [[5.5], [4.5]],
    ])
    _, physical_corrected, _ = correct_identity_sequence(
        physical_probabilities,
        configured,
        animal_ids,
        method="temporal_viterbi",
        track_positions=swapped_tracks,
        temporal_motion_scale=1.0,
        temporal_motion_weight=1.0,
    )
    expected_physical = np.asarray(
        [["A", "B"]] * 3 + [["B", "A"]] * 3
    )
    if not np.array_equal(physical_corrected, expected_physical):
        raise AssertionError(f"Physical track-column swap was not retained: {physical_corrected}")

    _, exact_two, exact_scores, exact_diagnostics = correct_identity_sequence(
        physical_probabilities,
        configured,
        animal_ids,
        method="temporal_viterbi",
        track_positions=swapped_tracks,
        temporal_motion_scale=1.0,
        temporal_motion_weight=1.0,
        temporal_state_mode="exact",
        return_diagnostics=True,
    )
    _, auto_two, auto_scores, auto_diagnostics = correct_identity_sequence(
        physical_probabilities,
        configured,
        animal_ids,
        method="temporal_viterbi",
        track_positions=swapped_tracks,
        temporal_motion_scale=1.0,
        temporal_motion_weight=1.0,
        temporal_state_mode="auto",
        return_diagnostics=True,
    )
    if not np.array_equal(exact_two, auto_two) or not np.array_equal(
        exact_scores, auto_scores
    ):
        raise AssertionError("Two-animal auto mode changed exact Viterbi output")
    if auto_diagnostics["state_mode_resolved"] != "exact":
        raise AssertionError(auto_diagnostics)

    multi_count, multi_frames = 6, 18
    multi_ids = [f"M{index}" for index in range(multi_count)]
    truth_states = np.tile(np.arange(multi_count), (multi_frames, 1))
    truth_states[9:, :2] = truth_states[9:, [1, 0]]
    time = np.arange(multi_frames, dtype=np.float64)
    identity_positions = np.stack(
        [
            np.stack(
                [
                    np.full(multi_frames, identity * 20.0) + 0.2 * time,
                    np.sin(0.2 * time + identity),
                ],
                axis=1,
            )
            for identity in range(multi_count)
        ],
        axis=1,
    )
    track_positions = np.empty_like(identity_positions)
    for frame in range(multi_frames):
        track_positions[frame] = identity_positions[frame, truth_states[frame]]
    multi_probabilities = probabilities_from_assignments(
        truth_states.tolist(), confidence=0.9
    )
    for frame in range(9, 13):
        multi_probabilities[frame, 0] = (1.0 - 0.7) / (multi_count - 1)
        multi_probabilities[frame, 1] = (1.0 - 0.7) / (multi_count - 1)
        multi_probabilities[frame, 0, 0] = 0.7
        multi_probabilities[frame, 1, 1] = 0.7
    _, multi_corrected, _, multi_diagnostics = correct_identity_sequence(
        multi_probabilities,
        np.arange(multi_count),
        multi_ids,
        method="temporal_viterbi",
        track_positions=track_positions,
        temporal_motion_scale=1.0,
        temporal_motion_weight=2.0,
        temporal_switch_penalty=0.1,
        temporal_max_states=120,
        temporal_state_mode="auto",
        temporal_beam_width=32,
        temporal_candidate_states=128,
        return_diagnostics=True,
    )
    expected_multi = np.asarray(multi_ids, dtype=object)[truth_states]
    if not np.array_equal(multi_corrected, expected_multi):
        mismatch = np.argwhere(multi_corrected != expected_multi).tolist()
        raise AssertionError(f"Six-animal beam identity mismatches: {mismatch}")
    if (
        multi_diagnostics["state_mode_resolved"] != "beam"
        or multi_diagnostics["theoretical_permutation_state_count"] != 720
        or multi_diagnostics["retained_state_count"]["maximum"] > 32
        or multi_diagnostics["candidate_state_count"]["maximum"] > 128
    ):
        raise AssertionError(multi_diagnostics)
    try:
        correct_identity_sequence(
            multi_probabilities,
            np.arange(multi_count),
            multi_ids,
            method="temporal_viterbi",
            track_positions=track_positions,
            temporal_max_states=120,
            temporal_state_mode="exact",
        )
    except ValueError:
        exact_overflow_rejected = True
    else:
        exact_overflow_rejected = False
    if not exact_overflow_rejected:
        raise AssertionError("Six-animal unsafe exact decoder was not rejected")

    print(json.dumps({
        "success": True,
        "released_forward_fill_preserved": True,
        "brief_false_swap_suppressed": True,
        "physical_track_swap_retained": True,
        "two_animal_auto_exact_equal": True,
        "six_animal_beam_track_swap_recovered": True,
        "six_animal_theoretical_state_count": 720,
        "six_animal_maximum_retained_states": multi_diagnostics[
            "retained_state_count"
        ]["maximum"],
        "unsafe_exact_overflow_rejected": exact_overflow_rejected,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
