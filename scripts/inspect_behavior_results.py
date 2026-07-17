#!/usr/bin/env python3
"""Inspect and visualize official precomputed SBeA clustering outputs."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.io import loadmat


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-sample-cell", type=Path, required=True)
    parser.add_argument("--wc-struct", type=Path, required=True)
    parser.add_argument("--dist-mat", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def scalar_string(cell: np.ndarray) -> str:
    return str(np.asarray(cell).reshape(-1)[0])


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dsc = loadmat(args.data_sample_cell, squeeze_me=False, struct_as_record=False)["data_sample_cell"]
    if dsc.ndim != 2 or dsc.shape[1] < 8:
        raise ValueError(f"Unexpected data_sample_cell shape: {dsc.shape}")
    embeddings = np.vstack([np.asarray(value).reshape(-1) for value in dsc[:, 3]])
    labels = np.vstack([np.asarray(value).reshape(-1) for value in dsc[:, 7]]).astype(np.int64)
    dataset_names = [scalar_string(value) for value in dsc[:, 2]]
    if embeddings.shape != (dsc.shape[0], 2):
        raise ValueError(f"Unexpected embedding shape: {embeddings.shape}")
    if labels.shape != (dsc.shape[0], 2):
        raise ValueError(f"Unexpected label shape: {labels.shape}")
    if not np.isfinite(embeddings).all():
        raise ValueError("Behavior embeddings contain NaN or Inf")

    little_labels = labels[:, 0]
    much_labels = labels[:, 1]
    unique_little, little_counts = np.unique(little_labels, return_counts=True)
    unique_much, much_counts = np.unique(much_labels, return_counts=True)

    wc = loadmat(args.wc_struct, squeeze_me=True, struct_as_record=False)["wc_struct"]
    wc_fields = {
        field: list(np.asarray(getattr(wc, field)).shape)
        for field in wc._fieldnames
    }
    with h5py.File(args.dist_mat, "r") as handle:
        dist = handle["dist_mat_all"]
        raw_h5_shape = list(dist.shape)
        matlab_shape = list(reversed(dist.shape))
        dist_nan_count = 0
        dist_inf_count = 0
        dist_min = np.inf
        dist_max = -np.inf
        for start in range(0, dist.shape[1], 512):
            chunk = dist[:, start : start + 512]
            dist_nan_count += int(np.isnan(chunk).sum())
            dist_inf_count += int(np.isinf(chunk).sum())
            finite = chunk[np.isfinite(chunk)]
            if finite.size:
                dist_min = min(dist_min, float(finite.min()))
                dist_max = max(dist_max, float(finite.max()))

    summary = {
        "segments": int(dsc.shape[0]),
        "columns": int(dsc.shape[1]),
        "datasets": sorted(set(dataset_names)),
        "dataset_count": len(set(dataset_names)),
        "embedding_shape": list(embeddings.shape),
        "embedding_min": embeddings.min(axis=0).tolist(),
        "embedding_max": embeddings.max(axis=0).tolist(),
        "upper_cluster_count": int(unique_little.size),
        "lower_cluster_count": int(unique_much.size),
        "upper_cluster_sizes": dict(zip(map(str, unique_little), map(int, little_counts))),
        "lower_cluster_sizes": dict(zip(map(str, unique_much), map(int, much_counts))),
        "wc_fields": wc_fields,
        "dist_raw_h5_shape": raw_h5_shape,
        "dist_matlab_shape": matlab_shape,
        "dist_nan_count": dist_nan_count,
        "dist_inf_count": dist_inf_count,
        "dist_finite_min": dist_min,
        "dist_finite_max": dist_max,
    }

    figure, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)
    upper = axes[0].scatter(
        embeddings[:, 0], embeddings[:, 1], c=little_labels, cmap="tab20", s=5, alpha=0.75
    )
    axes[0].set_title(f"Upper clusters ({unique_little.size})")
    figure.colorbar(upper, ax=axes[0], label="upper cluster")
    lower = axes[1].scatter(
        embeddings[:, 0], embeddings[:, 1], c=much_labels, cmap="turbo", s=5, alpha=0.75
    )
    axes[1].set_title(f"Lower clusters ({unique_much.size})")
    figure.colorbar(lower, ax=axes[1], label="lower cluster")
    for ax in axes:
        ax.set_xlabel("embedding 1")
        ax.set_ylabel("embedding 2")
        ax.set_aspect("equal", adjustable="box")
    atlas_path = args.output_dir / "official_precomputed_behavior_atlas.png"
    figure.savefig(atlas_path, dpi=180)
    plt.close(figure)

    transitions: Counter[tuple[int, int]] = Counter()
    for index in range(1, len(dataset_names)):
        if dataset_names[index] == dataset_names[index - 1]:
            transitions[(int(little_labels[index - 1]), int(little_labels[index]))] += 1
    graph = nx.DiGraph()
    positions: dict[int, np.ndarray] = {}
    for label, count in zip(unique_little, little_counts):
        label_int = int(label)
        graph.add_node(label_int, count=int(count))
        positions[label_int] = np.median(embeddings[little_labels == label], axis=0)
    nonself = [count for (left, right), count in transitions.items() if left != right]
    threshold = float(np.percentile(nonself, 65)) if nonself else np.inf
    for (left, right), count in transitions.items():
        if left != right and count >= threshold:
            graph.add_edge(left, right, weight=count)
    max_edge = max((data["weight"] for _, _, data in graph.edges(data=True)), default=1)

    figure, ax = plt.subplots(figsize=(9, 8), constrained_layout=True)
    ax.scatter(embeddings[:, 0], embeddings[:, 1], c="0.85", s=2, alpha=0.35)
    nx.draw_networkx_nodes(
        graph,
        positions,
        ax=ax,
        node_color=list(graph.nodes),
        cmap=plt.get_cmap("tab20"),
        node_size=[180 + graph.nodes[node]["count"] * 0.25 for node in graph.nodes],
        edgecolors="black",
        linewidths=0.6,
    )
    nx.draw_networkx_labels(graph, positions, ax=ax, font_size=8)
    nx.draw_networkx_edges(
        graph,
        positions,
        ax=ax,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=10,
        width=[0.5 + 4 * data["weight"] / max_edge for _, _, data in graph.edges(data=True)],
        alpha=0.5,
        connectionstyle="arc3,rad=0.08",
    )
    ax.set_title("Upper-cluster transition graph on official embedding")
    ax.set_xlabel("embedding 1")
    ax.set_ylabel("embedding 2")
    ax.set_aspect("equal", adjustable="box")
    graph_path = args.output_dir / "official_precomputed_transition_graph.png"
    figure.savefig(graph_path, dpi=180)
    plt.close(figure)

    summary["transition_edge_count_all"] = len(transitions)
    summary["transition_edge_count_rendered"] = graph.number_of_edges()
    summary["transition_render_threshold"] = threshold
    summary_path = args.output_dir / "official_behavior_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "summary": str(summary_path),
                "atlas": str(atlas_path),
                "transition_graph": str(graph_path),
                **summary,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
