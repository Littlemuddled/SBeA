"""官方式多seed行为图谱的确定性共识聚类。

单次官方 Mapper 使用 DTAK→UMAP→密度/watershed，UMAP随机布局可能使最终簇发生明显
变化。本模块不修改DTAK、ACA或每次官方式聚类，而是对至少三次独立单seed结果构造
模块共分配矩阵，再用确定性的平均链接层次聚类形成共识。UMAP仍用于共识图谱可视化，
但最终标签不再依赖某一次二维布局。
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

import cv2
import matplotlib
import networkx as nx
import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from umap import UMAP

from sbea_linux.behavior.cluster_io import read_cluster_timeline

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"共识输入缺失或为空: {path}")
    return {"path": str(path), "size_bytes": path.stat().st_size, "sha256": _sha256(path)}


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"行为摘要根节点不是对象: {path}")
    return value


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _canonical_labels(labels: np.ndarray) -> np.ndarray:
    """按每簇首次出现的模块顺序重编号，消除层次树内部编号差异。"""

    values = np.asarray(labels, dtype=np.int64)
    order = sorted(np.unique(values), key=lambda label: int(np.flatnonzero(values == label)[0]))
    mapping = {int(label): index + 1 for index, label in enumerate(order)}
    return np.asarray([mapping[int(label)] for label in values], dtype=np.int64)


def _consensus_labels(coassignment: np.ndarray, cluster_count: int) -> np.ndarray:
    if not 2 <= cluster_count < coassignment.shape[0]:
        raise ValueError("consensus cluster_count must be in [2,module_count)")
    distance = np.clip(1.0 - np.asarray(coassignment, dtype=np.float64), 0.0, 1.0)
    distance = (distance + distance.T) / 2.0
    np.fill_diagonal(distance, 0.0)
    tree = linkage(squareform(distance, checks=True), method="average", optimal_ordering=True)
    labels = cut_tree(tree, n_clusters=[cluster_count]).reshape(-1) + 1
    return _canonical_labels(labels)


def _coassignment(label_sets: Iterable[np.ndarray]) -> np.ndarray:
    values = [np.asarray(labels, dtype=np.int64) for labels in label_sets]
    if not values or len({labels.shape for labels in values}) != 1:
        raise ValueError("共识label sets必须非空且形状一致")
    matrix = np.zeros((values[0].size, values[0].size), dtype=np.float32)
    for labels in values:
        matrix += (labels[:, None] == labels[None, :]).astype(np.float32)
    matrix /= float(len(values))
    return matrix


def _frame_labels(module_labels: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    result = np.empty(int(ends[-1]), dtype=np.int64)
    for start, end, label in zip(starts, ends, module_labels):
        result[start:end] = label
    return result


def _cluster_confidence(coassignment: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    within = []
    margins = []
    unique = np.unique(labels)
    for index, label in enumerate(labels):
        own = np.flatnonzero(labels == label)
        own = own[own != index]
        own_mean = float(coassignment[index, own].mean()) if own.size else 1.0
        alternatives = [
            float(coassignment[index, labels == other].mean())
            for other in unique
            if other != label
        ]
        other_max = max(alternatives, default=0.0)
        within.append(own_mean)
        margins.append(own_mean - other_max)
    return {
        "mean_within_cluster_coassignment": float(np.mean(within)),
        "minimum_within_cluster_coassignment": float(np.min(within)),
        "mean_coassignment_margin": float(np.mean(margins)),
        "minimum_coassignment_margin": float(np.min(margins)),
    }


def build_behavior_consensus(
    *,
    map_roots: Iterable[Path],
    output_dir: Path,
    cluster_count: int | None = None,
    embedding_seed: int = 0,
    embedding_neighbors: int = 199,
    embedding_min_dist: float = 0.051,
    maximum_modules: int = 5000,
    minimum_mean_member_ari: float = 0.5,
    minimum_leave_one_out_ari: float = 0.9,
) -> dict[str, Any]:
    """构建共识标签、UMAP图和转换图，并用留一法检查共识稳健性。"""

    roots = sorted({Path(path).expanduser().resolve() for path in map_roots})
    if len(roots) < 3:
        raise ValueError("行为共识至少需要三个不同的单seed map root")
    if len(roots) % 2 == 0:
        raise ValueError("行为共识要求奇数个seed，避免自动簇数中位数出现二义性")
    if not 0 <= minimum_mean_member_ari <= 1 or not 0 <= minimum_leave_one_out_ari <= 1:
        raise ValueError("ARI门禁必须在[0,1]")

    records = []
    reference_starts = reference_ends = None
    seen_seeds: set[int] = set()
    for root in roots:
        clusters_path = root / "clusters.csv"
        summary_path = root / "behavior_summary.json"
        summary = _json(summary_path)
        timeline = read_cluster_timeline(clusters_path)
        parameters = summary.get("parameters")
        if not isinstance(parameters, dict) or not isinstance(parameters.get("random_seed"), int):
            raise RuntimeError(f"单seed行为摘要缺少可审计random_seed: {summary_path}")
        seed = int(parameters["random_seed"])
        if seed in seen_seeds:
            raise RuntimeError(f"行为共识出现重复random_seed={seed}")
        seen_seeds.add(seed)
        if int(summary.get("frame_count", -1)) != len(timeline["frame_labels"]):
            raise RuntimeError(f"行为摘要帧数与clusters.csv不一致: {root}")
        if int(summary.get("module_count", -1)) != len(timeline["module_labels"]):
            raise RuntimeError(f"行为摘要模块数与clusters.csv不一致: {root}")
        if int(summary.get("cluster_count", -1)) != len(np.unique(timeline["module_labels"])):
            raise RuntimeError(f"行为摘要簇数与clusters.csv不一致: {root}")
        if int(summary.get("nan_count", -1)) != 0:
            raise RuntimeError(f"单seed行为图谱含NaN: {root}")
        dtak_path = root / "dtak_similarity.npy"
        dtak = np.load(dtak_path, mmap_mode="r")
        module_count = len(timeline["module_labels"])
        if (
            dtak.shape != (module_count, module_count)
            or not np.isfinite(dtak).all()
            or float(np.max(np.abs(np.diag(dtak) - 1.0))) > 1e-8
        ):
            raise RuntimeError(f"单seed DTAK矩阵无效: {dtak_path}")
        if reference_starts is None:
            reference_starts = timeline["starts"]
            reference_ends = timeline["ends"]
        elif not (
            np.array_equal(reference_starts, timeline["starts"])
            and np.array_equal(reference_ends, timeline["ends"])
        ):
            raise RuntimeError("共识输入的L2模块边界不同，不能把切分差异伪装成聚类随机性")
        records.append(
            {
                "root": root,
                "seed": seed,
                "summary": summary,
                "timeline": timeline,
                "summary_fingerprint": _fingerprint(summary_path),
                "clusters_fingerprint": _fingerprint(clusters_path),
                "dtak_fingerprint": _fingerprint(dtak_path),
            }
        )
    # 路径层级在统一runner和独立脚本中不同；按seed排序后，来源清单和浮点累加顺序
    # 都只由实验协议决定，不受目录命名影响。
    records.sort(key=lambda record: int(record["seed"]))
    assert reference_starts is not None and reference_ends is not None
    module_count = len(reference_starts)
    if module_count > maximum_modules:
        raise RuntimeError(
            f"共识模块数{module_count}超过maximum_modules={maximum_modules}，拒绝意外大矩阵"
        )

    module_label_sets = [record["timeline"]["module_labels"] for record in records]
    frame_label_sets = [record["timeline"]["frame_labels"] for record in records]
    observed_cluster_counts = [len(np.unique(labels)) for labels in module_label_sets]
    selected_cluster_count = (
        int(cluster_count) if cluster_count is not None else int(np.median(observed_cluster_counts))
    )
    coassignment = _coassignment(module_label_sets)
    labels = _consensus_labels(coassignment, selected_cluster_count)
    consensus_frames = _frame_labels(labels, reference_starts, reference_ends)

    member_aris = [float(adjusted_rand_score(consensus_frames, values)) for values in frame_label_sets]
    pairwise_aris = [
        float(adjusted_rand_score(frame_label_sets[left], frame_label_sets[right]))
        for left, right in combinations(range(len(frame_label_sets)), 2)
    ]
    leave_one_out_aris = []
    for omitted in range(len(module_label_sets)):
        subset = [values for index, values in enumerate(module_label_sets) if index != omitted]
        subset_labels = _consensus_labels(_coassignment(subset), selected_cluster_count)
        subset_frames = _frame_labels(subset_labels, reference_starts, reference_ends)
        leave_one_out_aris.append(float(adjusted_rand_score(consensus_frames, subset_frames)))

    embedding = UMAP(
        n_neighbors=min(embedding_neighbors, module_count - 1),
        min_dist=embedding_min_dist,
        n_components=2,
        metric="euclidean",
        random_state=embedding_seed,
        n_jobs=1,
    ).fit_transform(coassignment)
    embedding = StandardScaler().fit_transform(embedding)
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

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "consensus_coassignment.npy", coassignment)
    np.save(output_dir / "consensus_embedding.npy", embedding)
    np.savez_compressed(
        output_dir / "consensus_labels.npz",
        module_labels=labels,
        frame_labels=consensus_frames,
        starts=reference_starts,
        ends=reference_ends,
    )
    clusters_path = output_dir / "clusters.csv"
    with clusters_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["module", "start_frame", "end_frame", "embedding_x", "embedding_y", "cluster"])
        for index in range(module_count):
            writer.writerow(
                [index, reference_starts[index], reference_ends[index], embedding[index, 0], embedding[index, 1], labels[index]]
            )
    edges_path = output_dir / "transition_edges.csv"
    with edges_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source_cluster", "target_cluster", "transition_count"])
        for (left, right), weight in sorted(transitions.items()):
            if left != right:
                writer.writerow([left, right, weight])

    order = np.argsort(labels, kind="stable")
    figure = plt.figure(figsize=(15, 10), constrained_layout=True)
    grid = figure.add_gridspec(2, 2, height_ratios=[1, 2.4])
    timeline = figure.add_subplot(grid[0, :])
    timeline.imshow(consensus_frames[None, :], aspect="auto", cmap="turbo", interpolation="nearest")
    timeline.set_yticks([])
    timeline.set_title("Consensus frame-level behavior clusters")
    scatter = figure.add_subplot(grid[1, 0])
    plot = scatter.scatter(embedding[:, 0], embedding[:, 1], c=labels, cmap="turbo", s=12)
    scatter.set_title(f"Consensus UMAP: {selected_cluster_count} clusters")
    figure.colorbar(plot, ax=scatter)
    heatmap = figure.add_subplot(grid[1, 1])
    shown = heatmap.imshow(coassignment[np.ix_(order, order)], cmap="viridis", vmin=0, vmax=1, aspect="auto")
    heatmap.set_title("Seed co-assignment, sorted by consensus")
    figure.colorbar(shown, ax=heatmap)
    overview = output_dir / "behavior_consensus_overview.png"
    figure.savefig(overview, dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 8), constrained_layout=True)
    axis.scatter(embedding[:, 0], embedding[:, 1], c="0.87", s=5)
    nx.draw_networkx(
        graph,
        positions,
        ax=axis,
        node_size=[120 + graph.nodes[node]["count"] * 3 for node in graph.nodes],
        width=[0.5 + np.log1p(graph.edges[edge]["weight"]) for edge in graph.edges],
        arrows=True,
        font_size=8,
    )
    axis.set_title("Consensus behavior transition graph")
    graph_path = output_dir / "behavior_consensus_graph.png"
    figure.savefig(graph_path, dpi=180)
    plt.close(figure)
    for path in (overview, graph_path):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None or image.size == 0 or float(image.std()) < 1e-3:
            raise RuntimeError(f"共识行为图无法解码或为空: {path}")

    mean_member_ari = float(np.mean(member_aris))
    minimum_loo_ari = float(np.min(leave_one_out_aris))
    checks = [
        {
            "name": "mean_consensus_to_member_frame_ari",
            "measured": mean_member_ari,
            "threshold": minimum_mean_member_ari,
            "passed": mean_member_ari >= minimum_mean_member_ari,
        },
        {
            "name": "minimum_leave_one_seed_out_consensus_ari",
            "measured": minimum_loo_ari,
            "threshold": minimum_leave_one_out_ari,
            "passed": minimum_loo_ari >= minimum_leave_one_out_ari,
        },
    ]
    quality_passed = all(item["passed"] for item in checks)
    report = {
        "execution_completed": True,
        "success": quality_passed,
        "quality_passed": quality_passed,
        "method": "official_single_seed_DTAK_UMAP_density_watershed_coassignment_consensus",
        "dtak_replaced_by_dtw": False,
        "input_seed_count": len(records),
        "input_seeds": [record["seed"] for record in records],
        "frame_count": int(reference_ends[-1]),
        "module_count": module_count,
        "observed_single_seed_cluster_counts": observed_cluster_counts,
        "consensus_cluster_count": selected_cluster_count,
        "cluster_count_selection": "explicit" if cluster_count is not None else "median_of_odd_seed_ensemble",
        "member_frame_ari": member_aris,
        "mean_member_frame_ari": mean_member_ari,
        "pairwise_member_frame_ari": pairwise_aris,
        "mean_pairwise_member_frame_ari": float(np.mean(pairwise_aris)),
        "leave_one_seed_out_consensus_ari": leave_one_out_aris,
        "minimum_leave_one_seed_out_consensus_ari": minimum_loo_ari,
        "coassignment_confidence": _cluster_confidence(coassignment, labels),
        "embedding": {
            "algorithm": "UMAP",
            "random_seed": embedding_seed,
            "neighbors": min(embedding_neighbors, module_count - 1),
            "min_dist": embedding_min_dist,
            "used_for_final_labels": False,
        },
        "quality_checks": checks,
        "inputs": [
            {
                "root": str(record["root"]),
                "random_seed": record["seed"],
                "summary": record["summary_fingerprint"],
                "clusters": record["clusters_fingerprint"],
                "dtak_similarity": record["dtak_fingerprint"],
            }
            for record in records
        ],
        "cluster_sizes": {
            str(label): int(np.sum(labels == label)) for label in np.unique(labels)
        },
        "transition_edge_count": int(graph.number_of_edges()),
        "output_files": [
            "consensus_coassignment.npy",
            "consensus_embedding.npy",
            "consensus_labels.npz",
            "clusters.csv",
            "transition_edges.csv",
            "behavior_consensus_overview.png",
            "behavior_consensus_graph.png",
        ],
    }
    _atomic_json(output_dir / "behavior_consensus_summary.json", report)
    return report
