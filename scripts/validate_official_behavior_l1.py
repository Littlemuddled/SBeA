#!/usr/bin/env python3
"""Run released BeA L1 UMAP/k-means/merge logic against an official social struct."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import umap
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.behavior_decomposition import boundary_match, merge_batched_pose_labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--social-struct", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--modality", choices=("movement", "speed", "distance"), default="movement")
    parser.add_argument("--random-seed", type=int, default=1234)
    parser.add_argument("--kmeans-repetitions", type=int, default=50)
    return parser.parse_args()


def read_cell_arrays(handle: h5py.File, path: str) -> list[np.ndarray]:
    return [np.asarray(handle[reference]) for reference in handle[path][()].ravel()]


def main() -> int:
    args = parse_args()
    started = time.time()
    with h5py.File(args.social_struct, "r") as handle:
        sbea = handle["SBeA"]
        if args.modality == "movement":
            features = np.asarray(sbea["RawData/selseg"])
            decomposition = sbea["SBeA_DecData"]
        elif args.modality == "speed":
            features = np.concatenate(read_cell_arrays(handle, "/SBeA/RawData/speed"), axis=1)
            decomposition = sbea["SBeA_DecData_speed"]
        else:
            features = np.asarray(sbea["RawData/dist_body"])
            decomposition = sbea["SBeA_DecData_dist"]
        official_labels = np.asarray(decomposition["L1/Seglist"]).reshape(-1).astype(np.int64)
        official_boundaries = (
            np.asarray(decomposition["L1/ReMap"]).reshape(-1).astype(np.int64) - 1
        )
        neighbors = 80
        minimum_distance = 0.3
        cluster_count = int(np.asarray(sbea["Param/segpar/kF"])[0, 0])
        maximum_length = int(np.asarray(sbea["Param/segpar/redL"])[0, 0])
        batch_length = int(np.asarray(sbea["Param/batch/batch_length"])[0, 0])

    if features.shape[0] % batch_length:
        raise RuntimeError(
            f"Frame count {features.shape[0]} is not divisible by batch_length {batch_length}"
        )
    embedding_batches = []
    label_batches = []
    for batch_index, start in enumerate(range(0, features.shape[0], batch_length)):
        batch = features[start : start + batch_length]
        reducer = umap.UMAP(
            n_neighbors=neighbors,
            min_dist=minimum_distance,
            n_components=2,
            metric="euclidean",
            random_state=args.random_seed + batch_index,
            n_jobs=1,
        )
        batch_embedding = reducer.fit_transform(batch)
        batch_labels = KMeans(
            n_clusters=cluster_count,
            n_init=args.kmeans_repetitions,
            random_state=args.random_seed + batch_index,
        ).fit_predict(batch_embedding)
        embedding_batches.append(batch_embedding)
        label_batches.append(batch_labels)
    embedding = np.concatenate(embedding_batches)
    labels = np.concatenate(label_batches)
    boundaries = merge_batched_pose_labels(labels, maximum_length, batch_length)
    if labels.shape != official_labels.shape:
        raise RuntimeError(f"Label shape {labels.shape} != official {official_labels.shape}")
    summary = {
        "source": str(args.social_struct),
        "modality": args.modality,
        "frame_count": int(features.shape[0]),
        "feature_count": int(features.shape[1]),
        "umap_neighbors": neighbors,
        "umap_min_dist": minimum_distance,
        "cluster_count": cluster_count,
        "kmeans_repetitions": args.kmeans_repetitions,
        "maximum_segment_length": maximum_length,
        "batch_length": batch_length,
        "batch_count": int(features.shape[0] // batch_length),
        "random_seed": args.random_seed,
        "label_ari": float(adjusted_rand_score(official_labels, labels)),
        "label_nmi": float(normalized_mutual_info_score(official_labels, labels)),
        "boundary_exact": boundary_match(boundaries, official_boundaries, tolerance=0),
        "boundary_within_1": boundary_match(boundaries, official_boundaries, tolerance=1),
        "boundary_within_2": boundary_match(boundaries, official_boundaries, tolerance=2),
        "elapsed_seconds": time.time() - started,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_dir / f"l1_{args.modality}.npz",
        embedding=embedding,
        labels=labels,
        boundaries=boundaries,
        official_labels=official_labels,
        official_boundaries=official_boundaries,
    )
    (args.output_dir / f"l1_{args.modality}_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
