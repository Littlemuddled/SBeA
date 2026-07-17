#!/usr/bin/env python3
"""Run the released BeA L1 UMAP/k-means/merge algorithm on Python social features."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import umap
from sklearn.cluster import KMeans


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.behavior_decomposition import merge_pose_labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--social-features", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--neighbors", type=int, default=80)
    parser.add_argument("--umap-min-dist", type=float, default=0.3)
    parser.add_argument("--cluster-count", type=int, default=96)
    parser.add_argument("--kmeans-repetitions", type=int, default=50)
    parser.add_argument("--maximum-segment-length", type=int, default=5)
    parser.add_argument("--batch-length", type=int, default=9000)
    parser.add_argument("--random-seed", type=int, default=1234)
    return parser.parse_args()


def decompose_modality(
    features: np.ndarray, args: argparse.Namespace
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    embeddings = []
    labels = []
    boundaries = []
    batch_sizes = []
    for batch_index, start in enumerate(range(0, features.shape[0], args.batch_length)):
        batch = features[start : start + args.batch_length]
        if batch.shape[0] <= args.cluster_count:
            raise ValueError(
                f"Batch has {batch.shape[0]} frames, not more than {args.cluster_count} clusters"
            )
        embedding = umap.UMAP(
            n_neighbors=min(args.neighbors, batch.shape[0] - 1),
            min_dist=args.umap_min_dist,
            n_components=2,
            metric="euclidean",
            random_state=args.random_seed + batch_index,
            n_jobs=1,
        ).fit_transform(batch)
        batch_labels = KMeans(
            n_clusters=args.cluster_count,
            n_init=args.kmeans_repetitions,
            random_state=args.random_seed + batch_index,
        ).fit_predict(embedding)
        embeddings.append(embedding)
        labels.append(batch_labels)
        boundaries.append(
            merge_pose_labels(batch_labels, args.maximum_segment_length) + start
        )
        batch_sizes.append(int(batch.shape[0]))
    return (
        np.concatenate(embeddings),
        np.concatenate(labels),
        np.concatenate(boundaries),
        batch_sizes,
    )


def main() -> int:
    args = parse_args()
    if args.batch_length < 1:
        raise ValueError("batch-length must be positive")
    source = np.load(args.social_features)
    required = {"selseg", "speed", "dist_body"}
    if not required <= set(source.files):
        raise KeyError(f"Missing arrays: {sorted(required - set(source.files))}")
    modalities = {
        "movement": np.asarray(source["selseg"], dtype=np.float64),
        "speed": np.asarray(source["speed"], dtype=np.float64).reshape(
            source["speed"].shape[0], -1
        ),
        "distance": np.asarray(source["dist_body"], dtype=np.float64),
    }
    frame_counts = {values.shape[0] for values in modalities.values()}
    if len(frame_counts) != 1 or not all(np.isfinite(values).all() for values in modalities.values()):
        raise ValueError("All modality arrays must have equal finite frame counts")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    summaries = {}
    all_boundaries = []
    for modality, features in modalities.items():
        modality_started = time.time()
        embedding, labels, boundaries, batch_sizes = decompose_modality(features, args)
        np.savez_compressed(
            args.output_dir / f"l1_{modality}.npz",
            embedding=embedding,
            labels=labels,
            boundaries=boundaries,
        )
        all_boundaries.append(boundaries)
        summaries[modality] = {
            "feature_count": int(features.shape[1]),
            "boundary_count_with_batch_joins": int(boundaries.size),
            "unique_boundary_count": int(np.unique(boundaries).size),
            "cluster_count_observed": int(np.unique(labels).size),
            "batch_sizes": batch_sizes,
            "elapsed_seconds": time.time() - modality_started,
        }

    union = np.unique(np.concatenate(all_boundaries))
    frame_count = frame_counts.pop()
    if union[0] != 0 or union[-1] != frame_count:
        raise RuntimeError("L1 boundary union does not cover the full recording")
    boundary_sets = [set(values.tolist()) for values in all_boundaries]
    with (args.output_dir / "l1_segments.csv").open("w", newline="", encoding="utf-8") as handle:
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
    summary = {
        "source": str(args.social_features),
        "level": "L1 pose/feature decomposition",
        "is_final_sbea_l2_segmentation": False,
        "frame_count": frame_count,
        "union_segment_count": int(union.size - 1),
        "parameters": {
            "neighbors": args.neighbors,
            "umap_min_dist": args.umap_min_dist,
            "cluster_count": args.cluster_count,
            "kmeans_repetitions": args.kmeans_repetitions,
            "maximum_segment_length": args.maximum_segment_length,
            "batch_length": args.batch_length,
            "random_seed": args.random_seed,
        },
        "modalities": summaries,
        "elapsed_seconds": time.time() - started,
        "output_files": [
            "l1_movement.npz",
            "l1_speed.npz",
            "l1_distance.npz",
            "l1_segments.csv",
        ],
    }
    (args.output_dir / "l1_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
