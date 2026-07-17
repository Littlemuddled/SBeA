#!/usr/bin/env python3
"""Run the released one-level ACA iterations and emit three-modality L2 segments."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.aca import aligned_cluster_analysis


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--l1-dir", type=Path, required=True)
    parser.add_argument("--initial-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cluster-count", type=int, default=20)
    parser.add_argument("--maximum-length", type=int, default=12)
    parser.add_argument("--maximum-iterations", type=int, default=30)
    parser.add_argument("--device", default="cpu", help="cpu or cuda:N for segment-DTAK")
    parser.add_argument(
        "--require-convergence",
        action="store_true",
        help="Fail when ACA reaches the official iteration cap without a fixed point",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    summaries = {}
    raw_boundaries = []
    for modality in ("movement", "speed", "distance"):
        l1 = np.load(args.l1_dir / f"l1_{modality}.npz")
        initial = np.load(args.initial_dir / f"l2_initial_{modality}.npz")
        l1_boundaries = np.asarray(l1["boundaries"], dtype=np.int64)
        kernel = np.asarray(initial["kernel"], dtype=np.float64)
        modality_started = time.time()
        result = aligned_cluster_analysis(
            kernel,
            starts=np.asarray(initial["starts"], dtype=np.int64),
            segment_labels=np.asarray(initial["segment_labels"], dtype=np.int64),
            cluster_count=args.cluster_count,
            maximum_length=args.maximum_length,
            maximum_iterations=args.maximum_iterations,
            segment_device=args.device,
        )
        starts = np.asarray(result["starts"], dtype=np.int64)
        if starts[0] != 0 or starts[-1] != kernel.shape[0] or np.any(np.diff(starts) <= 0):
            raise RuntimeError(f"Invalid ACA coverage for {modality}")
        raw = l1_boundaries[starts]
        raw_boundaries.append(raw)
        np.savez_compressed(
            args.output_dir / f"l2_{modality}.npz",
            raw_frame_boundaries=raw,
            **result,
        )
        summaries[modality] = {
            "segment_count": int(starts.size - 1),
            "raw_frame_minimum_length": int(np.diff(raw).min()),
            "raw_frame_maximum_length": int(np.diff(raw).max()),
            "cluster_count_observed": int(np.unique(result["segment_labels"]).size),
            "iterations": int(result["iterations"]),
            "converged": bool(result["converged"]),
            "empty_class_stop": bool(result["empty_class_stop"]),
            "final_objective": float(result["objectives"][-1]),
            "elapsed_seconds": time.time() - modality_started,
        }

    union = np.unique(np.concatenate(raw_boundaries))
    frame_count = int(union[-1])
    boundary_sets = [set(value.tolist()) for value in raw_boundaries]
    with (args.output_dir / "l2_segments.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["segment_id", "start_frame", "end_frame", "movement", "speed", "distance"]
        )
        for index, (start, end) in enumerate(zip(union[:-1], union[1:])):
            writer.writerow(
                [
                    index,
                    int(start),
                    int(end),
                    int(start in boundary_sets[0]),
                    int(start in boundary_sets[1]),
                    int(start in boundary_sets[2]),
                ]
            )
    valid_result = all(
        not item["empty_class_stop"]
        and item["cluster_count_observed"] == args.cluster_count
        and np.isfinite(item["final_objective"])
        for item in summaries.values()
    )
    all_converged = all(item["converged"] for item in summaries.values())
    success = valid_result and (all_converged or not args.require_convergence)
    summary = {
        "source_l1": str(args.l1_dir),
        "source_initialization": str(args.initial_dir),
        "algorithm": "released one-level ACA recurrence",
        "implementation": "Numba ACA forward recurrence with exact configured segment-DTAK",
        "segment_dtak_device": args.device,
        "official_iteration_cap": args.maximum_iterations,
        "require_convergence": args.require_convergence,
        "frame_count": frame_count,
        "union_segment_count": int(union.size - 1),
        "modalities": summaries,
        "valid_result": valid_result,
        "all_converged": all_converged,
        "success": success,
        "elapsed_seconds": time.time() - started,
        "official_semantics": (
            "The released BeA v0.7.1 segAca.m returns the final valid segmentation "
            "after 30 iterations even when it has not reached a fixed point."
        ),
        "output_files": [
            "l2_movement.npz",
            "l2_speed.npz",
            "l2_distance.npz",
            "l2_segments.csv",
        ],
    }
    (args.output_dir / "l2_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary))
    return 0 if success else 2


if __name__ == "__main__":
    raise SystemExit(main())
