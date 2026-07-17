#!/usr/bin/env python3
"""Recompute a deterministic official-module subset through DTAK, UMAP, and watershed."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter
from skimage.segmentation import watershed
from sklearn.preprocessing import StandardScaler
from umap import UMAP


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data-sample-cell", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--module-count", type=int, default=500)
    parser.add_argument("--similarity-path", type=Path)
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--density-precision", type=float, default=0.01)
    parser.add_argument("--density-sigma", type=float, default=24.0)
    parser.add_argument("--umap-min-dist", type=float, default=0.051)
    return parser.parse_args()


def scalar_string(value: object) -> str:
    return str(np.asarray(value).reshape(-1)[0])


def main() -> int:
    args = parse_args()
    sys.path.insert(0, str(args.repo))
    from sbea_linux.dtak_numba import pairwise_dtak_similarity

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cells = loadmat(args.data_sample_cell, squeeze_me=False, struct_as_record=False)["data_sample_cell"]
    count = len(cells) if args.module_count <= 0 else min(args.module_count, len(cells))
    if count < 20:
        raise RuntimeError("At least 20 modules are required")
    modules = [np.asarray(value, dtype=float) for value in cells[:count, 0]]
    dataset_names = [scalar_string(value) for value in cells[:count, 2]]
    scope = "full" if count == len(cells) else "subset"

    started = time.perf_counter()
    if args.similarity_path is None:
        similarity = pairwise_dtak_similarity(modules, sigma=args.sigma)
        similarity_source = "pairwise DTAK recomputed in this process"
    else:
        similarity = np.load(args.similarity_path, mmap_mode="r")
        similarity_source = str(args.similarity_path)
    dtak_seconds = time.perf_counter() - started
    expected_columns = count if args.similarity_path is None else similarity.shape[1]
    if similarity.shape != (count, expected_columns) or not np.isfinite(similarity).all():
        raise RuntimeError("Invalid DTAK similarity matrix")
    if args.similarity_path is None and not np.allclose(similarity, similarity.T):
        raise RuntimeError("Pairwise DTAK similarity matrix is not symmetric")
    if args.similarity_path is None and not np.allclose(np.diag(similarity), 1.0):
        raise RuntimeError("DTAK self-similarity is not one")
    if args.similarity_path is None:
        np.save(args.output_dir / "dtak_similarity.npy", similarity)

    neighbors = min(199, count - 1)
    started = time.perf_counter()
    embedding = UMAP(
        n_neighbors=neighbors,
        min_dist=args.umap_min_dist,
        metric="euclidean",
        n_components=2,
        random_state=args.random_state,
    ).fit_transform(similarity)
    umap_seconds = time.perf_counter() - started
    embedding = StandardScaler().fit_transform(embedding)
    np.save(args.output_dir / "embedding.npy", embedding)

    grid_points = np.rint(embedding / args.density_precision).astype(int)
    minimum = grid_points.min(axis=0)
    shifted = grid_points - minimum
    shape = tuple((shifted.max(axis=0) + 1).tolist())
    density = np.zeros(shape, dtype=float)
    np.add.at(density, (shifted[:, 0], shifted[:, 1]), 1.0)
    smoothed = gaussian_filter(density, sigma=args.density_sigma, mode="nearest")
    normalized = (smoothed - smoothed.min()) / max(float(np.ptp(smoothed)), np.finfo(float).eps)
    label_image = watershed(1.0 - normalized)
    labels = label_image[shifted[:, 0], shifted[:, 1]].astype(int)
    unique = np.unique(labels)
    relabel = {int(label): index for index, label in enumerate(unique, start=1)}
    labels = np.asarray([relabel[int(label)] for label in labels], dtype=int)

    transitions: Counter[tuple[int, int]] = Counter()
    for index in range(1, count):
        if dataset_names[index] == dataset_names[index - 1]:
            transitions[(int(labels[index - 1]), int(labels[index]))] += 1
    graph = nx.DiGraph()
    positions = {}
    for label in np.unique(labels):
        selection = labels == label
        graph.add_node(int(label), count=int(selection.sum()))
        positions[int(label)] = np.median(embedding[selection], axis=0)
    for (left, right), weight in transitions.items():
        if left != right:
            graph.add_edge(left, right, weight=int(weight))

    with (args.output_dir / "transition_edges.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source_cluster", "target_cluster", "transition_count"])
        for (left, right), weight in sorted(transitions.items()):
            if left != right:
                writer.writerow([left, right, weight])

    with (args.output_dir / "clusters.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["module_index", "dataset", "embedding_x", "embedding_y", "cluster"])
        for index in range(count):
            writer.writerow([index, dataset_names[index], embedding[index, 0], embedding[index, 1], labels[index]])

    figure, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    scatter = axes[0].scatter(embedding[:, 0], embedding[:, 1], c=labels, cmap="turbo", s=10)
    axes[0].set_title(f"Python SBeA {scope}: {len(np.unique(labels))} watershed clusters")
    figure.colorbar(scatter, ax=axes[0], label="cluster")
    axes[1].imshow(smoothed.T, origin="lower", cmap="hot", aspect="auto")
    axes[1].set_title("Embedding density used by watershed")
    for axis in axes:
        axis.set_xlabel("embedding 1")
        axis.set_ylabel("embedding 2")
    atlas_path = args.output_dir / f"behavior_atlas_{scope}.png"
    figure.savefig(atlas_path, dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 7), constrained_layout=True)
    axis.scatter(embedding[:, 0], embedding[:, 1], c="0.85", s=4)
    nonself_weights = np.asarray([data["weight"] for _, _, data in graph.edges(data=True)])
    render_threshold = float(np.percentile(nonself_weights, 65)) if len(nonself_weights) else np.inf
    rendered = nx.DiGraph()
    rendered.add_nodes_from(graph.nodes(data=True))
    rendered.add_edges_from(
        (left, right, data)
        for left, right, data in graph.edges(data=True)
        if data["weight"] >= render_threshold
    )
    max_render_weight = max(
        (data["weight"] for _, _, data in rendered.edges(data=True)), default=1
    )
    nx.draw_networkx(
        rendered,
        positions,
        ax=axis,
        node_size=[100 + rendered.nodes[node]["count"] * 2 for node in rendered.nodes],
        font_size=7,
        arrows=True,
        width=[
            0.5 + 5.0 * rendered.edges[edge]["weight"] / max_render_weight
            for edge in rendered.edges
        ],
    )
    axis.set_title(f"Python-recomputed {scope} behavior transition graph")
    graph_path = args.output_dir / f"behavior_graph_{scope}.png"
    figure.savefig(graph_path, dpi=180)
    plt.close(figure)

    summary = {
        "source": str(args.data_sample_cell),
        "module_count": count,
        "source_module_count": int(len(cells)),
        "subset": (
            "all official pre-cut modules" if count == len(cells)
            else "first contiguous modules; validation run, not the full official atlas"
        ),
        "similarity_source": similarity_source,
        "sigma": args.sigma,
        "dtak_shape": list(similarity.shape),
        "dtak_minimum": float(similarity.min()),
        "dtak_maximum": float(similarity.max()),
        "dtak_seconds": dtak_seconds,
        "umap_neighbors": neighbors,
        "umap_min_dist": args.umap_min_dist,
        "umap_random_state": args.random_state,
        "umap_seconds": umap_seconds,
        "density_precision": args.density_precision,
        "density_sigma_pixels": args.density_sigma,
        "cluster_count": int(len(np.unique(labels))),
        "cluster_sizes": {str(label): int(np.sum(labels == label)) for label in np.unique(labels)},
        "transition_edge_count": int(graph.number_of_edges()),
        "transition_edge_count_rendered": int(rendered.number_of_edges()),
        "transition_render_threshold": render_threshold,
        "atlas_path": str(atlas_path),
        "graph_path": str(graph_path),
        "nan_count": int(np.isnan(similarity).sum() + np.isnan(embedding).sum()),
        "algorithm_note": "DTAK is exact; Python UMAP 0.5.3 and skimage watershed replace the MATLAB implementations for this migration validation",
    }
    (args.output_dir / "behavior_subset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
