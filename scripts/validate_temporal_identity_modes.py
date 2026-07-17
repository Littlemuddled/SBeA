#!/usr/bin/env python3
"""Compare exact/auto/beam identity decoders on saved real ReID probabilities."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.reid import correct_identity_sequence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions-npz", type=Path, required=True)
    parser.add_argument("--reconstruction-npz", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    with np.load(args.predictions_npz, allow_pickle=True) as payload:
        probabilities = np.asarray(payload["probabilities"], dtype=np.float64)
        class_names = np.asarray(payload["class_names"], dtype=object).astype(str).tolist()
        animal_ids = np.asarray(
            payload["configured_animal_ids"], dtype=object
        ).astype(str).tolist()
        expected_corrected = np.asarray(
            payload["corrected_ids"], dtype=object
        ).astype(str)
        expected_scores = np.asarray(payload["assignment_scores"], dtype=np.float32)
    configured_classes = np.asarray(
        [class_names.index(identity) for identity in animal_ids], dtype=np.int64
    )
    with np.load(args.reconstruction_npz, allow_pickle=True) as payload:
        positions = np.asarray(payload["rotated_coords3d"], dtype=np.float64).mean(axis=2)
    positions = positions[: probabilities.shape[0]]
    common = {
        "probabilities": probabilities,
        "configured_classes": configured_classes,
        "animal_ids": animal_ids,
        "method": "temporal_viterbi",
        "track_positions": positions,
        "temporal_motion_scale": 50.0,
        "temporal_motion_weight": 0.5,
        "temporal_switch_penalty": 1.0,
        "temporal_max_states": 120,
        "return_diagnostics": True,
    }
    results = {}
    outputs = {}
    for mode, extra in (
        ("exact", {"temporal_state_mode": "exact"}),
        ("auto", {"temporal_state_mode": "auto"}),
        (
            "beam",
            {
                "temporal_state_mode": "beam",
                "temporal_beam_width": 2,
                "temporal_candidate_states": 2,
            },
        ),
    ):
        started = time.perf_counter()
        _, corrected, scores, diagnostics = correct_identity_sequence(
            **common, **extra
        )
        elapsed = time.perf_counter() - started
        corrected = np.asarray(corrected, dtype=object).astype(str)
        outputs[mode] = (corrected, np.asarray(scores, dtype=np.float32))
        results[mode] = {
            "elapsed_seconds": elapsed,
            "diagnostics": diagnostics,
            "different_saved_frames": int(
                np.count_nonzero(np.any(corrected != expected_corrected, axis=1))
            ),
            "saved_score_maximum_absolute_error": float(
                np.max(np.abs(scores - expected_scores))
            ),
        }
    for mode, (corrected, scores) in outputs.items():
        if not np.array_equal(corrected, expected_corrected):
            raise AssertionError(f"{mode} corrected identities changed from saved output")
        if float(np.max(np.abs(scores - expected_scores))) != 0.0:
            raise AssertionError(f"{mode} assignment scores changed from saved output")
    if results["auto"]["diagnostics"]["state_mode_resolved"] != "exact":
        raise AssertionError(results["auto"])
    if results["beam"]["diagnostics"]["state_mode_resolved"] != "beam":
        raise AssertionError(results["beam"])
    validation = {
        "success": True,
        "frame_count": int(probabilities.shape[0]),
        "track_count": int(probabilities.shape[1]),
        "theoretical_permutation_state_count": int(
            results["exact"]["diagnostics"]["theoretical_permutation_state_count"]
        ),
        "all_modes_corrected_ids_equal_saved": True,
        "all_modes_assignment_scores_equal_saved": True,
        "modes": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(validation, indent=2), encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(validation))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
