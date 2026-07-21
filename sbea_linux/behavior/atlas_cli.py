"""从收敛的 L2 分段构建短记录 SBeA 行为图谱。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import h5py
import networkx as nx
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.segmentation import watershed
from sklearn.preprocessing import StandardScaler
from umap import UMAP


from sbea_linux.dtak_numba import pairwise_dtak_similarity


def file_fingerprint(path: Path) -> dict[str, object]:
    """记录行为图谱真正消费的社会特征和L2边界内容。"""

    path = path.resolve()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--social-features", type=Path, required=True)
    parser.add_argument("--l2-segments", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--frame-neighbors", type=int, default=199)
    parser.add_argument("--module-neighbors", type=int, default=199)
    parser.add_argument("--umap-min-dist", type=float, default=0.051)
    parser.add_argument("--dtak-sigma", type=float, default=1.0)
    parser.add_argument("--density-precision", type=float, default=0.01)
    parser.add_argument("--density-sigma", type=float, default=24.0)
    parser.add_argument(
        "--parameter-scope",
        default="configured Python behavior mapping",
        help="Provenance note written verbatim to behavior_summary.json",
    )
    return parser.parse_args(argv)


def read_segments(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    starts = np.asarray([int(row["start_frame"]) for row in rows], dtype=np.int64)
    ends = np.asarray([int(row["end_frame"]) for row in rows], dtype=np.int64)
    if not rows or starts[0] != 0 or np.any(ends <= starts) or not np.array_equal(
        ends[:-1], starts[1:]
    ):
        raise ValueError("L2 segments must be non-empty, positive, and contiguous from frame zero")
    return starts, ends


def load_social_features(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if path.suffix.lower() == ".npz":
        source = np.load(path)
        required = {"selseg", "speed", "dist_body"}
        if not required <= set(source.files):
            raise KeyError(f"Missing arrays: {sorted(required - set(source.files))}")
        return source["selseg"], source["speed"], source["dist_body"]
    if path.suffix.lower() == ".mat":
        with h5py.File(path, "r") as handle:
            raw = handle["SBeA/RawData"]
            speed = np.stack(
                [np.asarray(handle[reference]) for reference in raw["speed"][()].ravel()],
                axis=1,
            )
            return np.asarray(raw["selseg"]), speed, np.asarray(raw["dist_body"])
    raise ValueError("social-features must be an NPZ or MATLAB v7.3 MAT file")


def main(argv: list[str] | None = None) -> int:
    """运行帧级UMAP、官方DTAK、模块聚类并输出转换图。"""

    args = parse_args(argv)
    started = time.time()
    movement_raw, speed_raw, distance_raw = load_social_features(args.social_features)
    movement = np.asarray(movement_raw, dtype=np.float64)
    speed = np.asarray(speed_raw, dtype=np.float64).reshape(movement.shape[0], -1)
    distance = np.asarray(distance_raw, dtype=np.float64)
    frame_features = np.concatenate([movement, speed, distance], axis=1)
    if not np.isfinite(frame_features).all():
        raise ValueError("Social frame features contain non-finite values")
    starts, ends = read_segments(args.l2_segments)
    if ends[-1] != frame_features.shape[0]:
        raise ValueError("L2 segments do not cover the social feature recording")
    if frame_features.shape[0] < 3 or starts.size < 3:
        raise ValueError("Behavior mapping requires at least three frames and three L2 modules")

    frame_started = time.time()
    frame_embedding = UMAP(
        n_neighbors=min(args.frame_neighbors, frame_features.shape[0] - 1),
        min_dist=args.umap_min_dist,
        n_components=2,
        metric="euclidean",
        random_state=args.random_seed,
        n_jobs=1,
    ).fit_transform(frame_features)
    frame_embedding = StandardScaler().fit_transform(frame_embedding)
    frame_seconds = time.time() - frame_started
    modules = [frame_embedding[start:end].T for start, end in zip(starts, ends)]

    dtak_started = time.time()
    similarity = pairwise_dtak_similarity(modules, sigma=args.dtak_sigma)
    dtak_seconds = time.time() - dtak_started
    if (
        not np.isfinite(similarity).all()
        or not np.allclose(similarity, similarity.T)
        or not np.allclose(np.diag(similarity), 1.0)
    ):
        raise RuntimeError("Invalid exact DTAK similarity matrix")

    module_started = time.time()
    embedding = UMAP(
        n_neighbors=min(args.module_neighbors, len(modules) - 1),
        min_dist=args.umap_min_dist,
        n_components=2,
        metric="euclidean",
        random_state=args.random_seed,
        n_jobs=1,
    ).fit_transform(similarity)
    embedding = StandardScaler().fit_transform(embedding)
    module_seconds = time.time() - module_started

    grid_points = np.rint(embedding / args.density_precision).astype(int)
    shifted = grid_points - grid_points.min(axis=0)
    shape = tuple((shifted.max(axis=0) + 1).tolist())
    density = np.zeros(shape, dtype=np.float64)
    np.add.at(density, (shifted[:, 0], shifted[:, 1]), 1.0)
    smoothed = gaussian_filter(density, sigma=args.density_sigma, mode="nearest")
    normalized = (smoothed - smoothed.min()) / max(
        float(np.ptp(smoothed)), np.finfo(np.float64).eps
    )
    label_image = watershed(1.0 - normalized)
    raw_labels = label_image[shifted[:, 0], shifted[:, 1]].astype(int)
    relabel = {
        int(label): index for index, label in enumerate(np.unique(raw_labels), start=1)
    }
    labels = np.asarray([relabel[int(label)] for label in raw_labels], dtype=np.int64)

    transitions: Counter[tuple[int, int]] = Counter(
        (int(left), int(right)) for left, right in zip(labels[:-1], labels[1:])
    )
    graph = nx.DiGraph()
    positions = {}
    for label in np.unique(labels):
        selected = labels == label
        graph.add_node(int(label), count=int(selected.sum()))
        positions[int(label)] = np.median(embedding[selected], axis=0)
    for (left, right), weight in transitions.items():
        if left != right:
            graph.add_edge(left, right, weight=int(weight))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "frame_embedding.npy", frame_embedding)
    np.save(args.output_dir / "dtak_similarity.npy", similarity)
    np.save(args.output_dir / "module_embedding.npy", embedding)
    with (args.output_dir / "clusters.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["module", "start_frame", "end_frame", "embedding_x", "embedding_y", "cluster"])
        for index in range(len(modules)):
            writer.writerow(
                [index, starts[index], ends[index], embedding[index, 0], embedding[index, 1], labels[index]]
            )
    with (args.output_dir / "transition_edges.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["source_cluster", "target_cluster", "transition_count"])
        for (left, right), weight in sorted(transitions.items()):
            if left != right:
                writer.writerow([left, right, weight])

    figure, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    scatter = axes[0].scatter(embedding[:, 0], embedding[:, 1], c=labels, cmap="turbo", s=18)
    axes[0].set_title(f"SBeA atlas: {len(np.unique(labels))} clusters")
    figure.colorbar(scatter, ax=axes[0])
    axes[1].imshow(smoothed.T, origin="lower", cmap="hot", aspect="auto")
    axes[1].set_title("Watershed density")
    atlas = args.output_dir / "behavior_atlas.png"
    figure.savefig(atlas, dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 7), constrained_layout=True)
    axis.scatter(embedding[:, 0], embedding[:, 1], c="0.85", s=8)
    nx.draw_networkx(
        graph,
        positions,
        ax=axis,
        node_size=[120 + graph.nodes[node]["count"] * 8 for node in graph.nodes],
        width=[0.5 + graph.edges[edge]["weight"] for edge in graph.edges],
        arrows=True,
        font_size=8,
    )
    axis.set_title("SBeA behavior transition graph")
    graph_path = args.output_dir / "behavior_graph.png"
    figure.savefig(graph_path, dpi=180)
    plt.close(figure)

    summary = {
        "source_social_features": str(args.social_features),
        "source_l2_segments": str(args.l2_segments),
        "input_fingerprints": {
            "social_features": file_fingerprint(args.social_features),
            "l2_segments": file_fingerprint(args.l2_segments),
        },
        "parameter_scope": args.parameter_scope,
        "parameters": {
            "random_seed": args.random_seed,
            "frame_neighbors": args.frame_neighbors,
            "module_neighbors": args.module_neighbors,
            "umap_min_dist": args.umap_min_dist,
            "dtak_sigma": args.dtak_sigma,
            "density_precision": args.density_precision,
            "density_sigma": args.density_sigma,
        },
        "frame_count": int(frame_features.shape[0]),
        "frame_feature_count": int(frame_features.shape[1]),
        "module_count": len(modules),
        "module_length_min": int((ends - starts).min()),
        "module_length_max": int((ends - starts).max()),
        "dtak_shape": list(similarity.shape),
        "dtak_minimum": float(similarity.min()),
        "dtak_maximum": float(similarity.max()),
        "dtak_diagonal_maximum_error": float(np.max(np.abs(np.diag(similarity) - 1.0))),
        "cluster_count": int(np.unique(labels).size),
        "cluster_sizes": {
            str(label): int(np.sum(labels == label)) for label in np.unique(labels)
        },
        "transition_edge_count": int(graph.number_of_edges()),
        "frame_umap_seconds": frame_seconds,
        "dtak_seconds": dtak_seconds,
        "module_umap_seconds": module_seconds,
        "elapsed_seconds": time.time() - started,
        "nan_count": int(
            np.isnan(frame_embedding).sum()
            + np.isnan(similarity).sum()
            + np.isnan(embedding).sum()
        ),
        "output_files": [
            "frame_embedding.npy",
            "dtak_similarity.npy",
            "module_embedding.npy",
            "clusters.csv",
            "transition_edges.csv",
            "behavior_atlas.png",
            "behavior_graph.png",
        ],
    }
    (args.output_dir / "behavior_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
