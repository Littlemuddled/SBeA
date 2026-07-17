#!/usr/bin/env python3
"""Numerical equivalence and timing checks for accelerated ACA primitives."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.aca import (
    aca_forward,
    aca_forward_reference,
    segment_dtak_kernel,
    segment_dtak_kernel_reference,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--initial-dir", type=Path)
    parser.add_argument("--modality", choices=("movement", "speed", "distance"), default="movement")
    parser.add_argument("--cluster-count", type=int, default=4)
    parser.add_argument("--maximum-length", type=int, default=12)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def synthetic() -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    rng = np.random.default_rng(20260716)
    features = rng.normal(size=(36, 5))
    squared = np.sum((features[:, None] - features[None]) ** 2, axis=2)
    kernel = np.exp(-squared / 4.0)
    starts = np.asarray([0, 4, 9, 15, 22, 29, 36], dtype=np.int64)
    labels = np.asarray([0, 1, 2, 0, 1, 2], dtype=np.int64)
    return kernel, starts, labels, 3, 8


def main() -> int:
    args = parse_args()
    if args.initial_dir:
        payload = np.load(args.initial_dir / f"l2_initial_{args.modality}.npz")
        kernel = np.asarray(payload["kernel"], dtype=np.float64)
        starts = np.asarray(payload["starts"], dtype=np.int64)
        labels = np.asarray(payload["segment_labels"], dtype=np.int64)
        cluster_count = args.cluster_count
        maximum_length = args.maximum_length
        source = str(args.initial_dir)
    else:
        kernel, starts, labels, cluster_count, maximum_length = synthetic()
        source = "deterministic synthetic kernel"

    reference_started = time.time()
    reference_segment = segment_dtak_kernel_reference(kernel, starts)
    reference_forward = aca_forward_reference(
        kernel, starts, labels, reference_segment, cluster_count, maximum_length
    )
    reference_seconds = time.time() - reference_started

    accelerated_started = time.time()
    accelerated_segment = segment_dtak_kernel(kernel, starts, device=args.device)
    accelerated_forward = aca_forward(
        kernel, starts, labels, accelerated_segment, cluster_count, maximum_length
    )
    accelerated_seconds = time.time() - accelerated_started
    segment_error = float(np.max(np.abs(reference_segment - accelerated_segment)))
    objective_error = float(np.max(np.abs(reference_forward[2] - accelerated_forward[2])))
    starts_equal = bool(np.array_equal(reference_forward[0], accelerated_forward[0]))
    classes_equal = bool(np.array_equal(reference_forward[1], accelerated_forward[1]))
    success = (
        segment_error <= 1e-12
        and objective_error <= 1e-10
        and starts_equal
        and classes_equal
    )
    result = {
        "success": success,
        "source": source,
        "modality": args.modality,
        "kernel_shape": list(kernel.shape),
        "segment_count": int(starts.size - 1),
        "device": args.device,
        "segment_dtak_maximum_absolute_error": segment_error,
        "objective_maximum_absolute_error": objective_error,
        "optimal_starts_equal": starts_equal,
        "optimal_classes_equal": classes_equal,
        "reference_seconds": reference_seconds,
        "accelerated_seconds_including_compilation": accelerated_seconds,
        "speedup_including_compilation": reference_seconds / accelerated_seconds,
    }
    print(json.dumps(result))
    return 0 if success else 2


if __name__ == "__main__":
    raise SystemExit(main())
