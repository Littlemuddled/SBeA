#!/usr/bin/env python3
"""Validate the Python temporal identity rule against released predid/corrpredid CSVs."""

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


def read_csv(path: Path) -> np.ndarray:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    values = np.asarray(rows[1:], dtype=object)
    if values.ndim != 2 or not values.size:
        raise ValueError(f"Invalid identity CSV: {path}")
    return values


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predid", type=Path, required=True)
    parser.add_argument("--corrpredid", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    predicted = read_csv(args.predid)
    expected = read_csv(args.corrpredid)
    if predicted.shape != expected.shape:
        raise ValueError(f"CSV shape mismatch: {predicted.shape} != {expected.shape}")
    animal_ids = sorted(np.unique(expected).tolist())
    probabilities = np.full(predicted.shape + (len(animal_ids),), 0.01, dtype=np.float64)
    for index, identity in enumerate(animal_ids):
        probabilities[:, :, index][predicted == identity] = 0.99
    _, corrected, _ = correct_identity_sequence(
        probabilities,
        np.arange(len(animal_ids)),
        animal_ids,
        method="official_forward_fill",
    )
    mismatches = int(np.count_nonzero(corrected != expected))
    summary = {
        "frame_count": int(predicted.shape[0]),
        "track_count": int(predicted.shape[1]),
        "animal_ids": animal_ids,
        "duplicate_input_frames": int(
            np.count_nonzero([len(set(row.tolist())) != predicted.shape[1] for row in predicted])
        ),
        "mismatched_elements": mismatches,
        "exact": mismatches == 0,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))
    return 0 if mismatches == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
