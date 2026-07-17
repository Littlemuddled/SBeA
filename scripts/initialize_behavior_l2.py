#!/usr/bin/env python3
"""Run the released propagative L2 initialization on Python L1 results."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.aca import propagative_initialization


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--l1-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cluster-count", type=int, default=20)
    parser.add_argument("--minimum-length", type=int, default=3)
    parser.add_argument("--maximum-length", type=int, default=12)
    parser.add_argument("--kernel-sigma", type=float, default=30.0)
    parser.add_argument("--kmeans-repetitions", type=int, default=50)
    parser.add_argument("--random-seed", type=int, default=1234)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}
    started = time.time()
    for modality_index, modality in enumerate(("movement", "speed", "distance")):
        source = np.load(args.l1_dir / f"l1_{modality}.npz")
        embedding = np.asarray(source["embedding"], dtype=np.float64)
        boundaries = np.asarray(source["boundaries"], dtype=np.int64)
        if boundaries[0] != 0 or boundaries[-1] != embedding.shape[0]:
            raise ValueError(f"Invalid L1 boundaries for {modality}")
        reduced = embedding[boundaries[:-1]]
        squared_distance = np.maximum(
            np.sum(reduced * reduced, axis=1)[:, None]
            + np.sum(reduced * reduced, axis=1)[None, :]
            - 2 * reduced @ reduced.T,
            0.0,
        )
        kernel = np.exp(
            -squared_distance / (2 * args.kernel_sigma**2 + np.finfo(np.float64).eps)
        )
        modality_started = time.time()
        result = propagative_initialization(
            kernel,
            cluster_count=args.cluster_count,
            minimum_length=args.minimum_length,
            maximum_length=args.maximum_length,
            kmeans_repetitions=args.kmeans_repetitions,
            random_seed=args.random_seed + modality_index,
        )
        starts = result["starts"]
        lengths = np.diff(starts)
        empty_classes = sorted(
            set(range(args.cluster_count)) - set(result["segment_labels"].tolist())
        )
        np.savez_compressed(
            args.output_dir / f"l2_initial_{modality}.npz",
            reduced_embedding=reduced,
            kernel=kernel,
            **result,
        )
        summaries[modality] = {
            "l1_reduced_count": int(reduced.shape[0]),
            "initial_segment_count": int(lengths.size),
            "minimum_segment_length_l1_units": int(lengths.min()),
            "maximum_segment_length_l1_units": int(lengths.max()),
            "empty_classes": empty_classes,
            "used_random_fallback": bool(result["used_random_fallback"]),
            "random_attempts": int(result["random_attempts"]),
            "elapsed_seconds": time.time() - modality_started,
        }
    success = all(not item["empty_classes"] for item in summaries.values())
    summary = {
        "source": str(args.l1_dir),
        "stage": "propagative L2 initialization before ACA/HACA iterations",
        "is_final_sbea_l2_segmentation": False,
        "parameters": {
            "cluster_count": args.cluster_count,
            "minimum_length": args.minimum_length,
            "maximum_length": args.maximum_length,
            "kernel_sigma": args.kernel_sigma,
            "kmeans_repetitions": args.kmeans_repetitions,
            "random_seed": args.random_seed,
        },
        "modalities": summaries,
        "success": success,
        "elapsed_seconds": time.time() - started,
    }
    (args.output_dir / "l2_initial_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary))
    return 0 if success else 2


if __name__ == "__main__":
    raise SystemExit(main())
