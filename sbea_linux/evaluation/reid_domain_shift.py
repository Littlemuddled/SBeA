"""ReID训练/验证域的图像统计、标签和路径泄漏诊断。"""

from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import cv2
import matplotlib
import numpy as np
from sklearn.decomposition import PCA

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D


def _read_manifest(path: Path, split: str) -> list[dict[str, str]]:
    path = path.resolve()
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"ReID域诊断manifest缺失或为空: {path}")
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    if not rows or set(rows[0]) != {"path", "label", "split"}:
        raise RuntimeError(f"ReID域诊断manifest列必须是path,label,split: {path}")
    selected = [row for row in rows if row["split"] == split]
    if not selected:
        raise RuntimeError(f"ReID域诊断manifest没有split={split}: {path}")
    return selected


def _validate_label_path(row: dict[str, str]) -> None:
    path = Path(row["path"])
    if not path.is_file():
        raise RuntimeError(f"ReID域诊断图片缺失: {path}")
    label = row["label"]
    # 公开文件既可能把身份放在父目录，也可能只编码在文件名中；两种都不匹配才报错。
    parent_matches = path.parent.name == label
    filename_matches = f"-{label}-" in path.name or path.name.startswith(label + "-")
    if not parent_matches and not filename_matches:
        raise RuntimeError(f"ReID标签与路径身份不一致: label={label} path={path}")


def _sample_by_class(
    rows: list[dict[str, str]], maximum_per_class: int
) -> list[dict[str, str]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        _validate_label_path(row)
        grouped[row["label"]].append(row)
    if len(grouped) < 2:
        raise RuntimeError("ReID域诊断至少需要两个身份")
    sampled: list[dict[str, str]] = []
    for label in sorted(grouped):
        values = sorted(grouped[label], key=lambda item: item["path"])
        count = min(maximum_per_class, len(values))
        indices = np.linspace(0, len(values) - 1, num=count, dtype=int)
        sampled.extend(values[int(index)] for index in indices)
    return sampled


def _feature(path: Path) -> tuple[np.ndarray, np.ndarray]:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise RuntimeError(f"ReID域诊断图片无法解码: {path}")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    means = rgb.reshape(-1, 3).mean(axis=0) / 255.0
    standard_deviations = rgb.reshape(-1, 3).std(axis=0) / 255.0
    histogram = cv2.calcHist(
        [hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]
    ).reshape(-1)
    histogram /= max(float(histogram.sum()), 1.0)
    # 低分辨率灰度保留四视角布局和背景强度，用于检测场景而非替代身份模型。
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    layout = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA).reshape(-1) / 255.0
    return np.concatenate([means, standard_deviations, histogram, layout]), image


def _macro_accuracy(labels: np.ndarray, predictions: np.ndarray) -> float:
    values = []
    for label in sorted(set(labels.tolist())):
        mask = labels == label
        values.append(float(np.mean(predictions[mask] == labels[mask])))
    return float(np.mean(values))


def _pairwise_centroid_distance(centroids: dict[str, np.ndarray]) -> float:
    names = sorted(centroids)
    values = [
        float(np.linalg.norm(centroids[names[left]] - centroids[names[right]]))
        for left in range(len(names))
        for right in range(left + 1, len(names))
    ]
    return float(np.mean(values)) if values else 0.0


def _validate_visual(path: Path) -> None:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0 or min(image.shape[:2]) < 32:
        raise RuntimeError(f"ReID域诊断可视化无法解码: {path}")
    if float(image.std()) < 1e-3:
        raise RuntimeError(f"ReID域诊断可视化是空白常量图: {path}")


def _write_montage(
    *, samples: list[dict[str, Any]], domains: list[str], labels: list[str], output: Path
) -> None:
    tile_width, tile_height = 180, 130
    canvas = np.full(
        ((len(labels) + 1) * tile_height, (len(domains) + 1) * tile_width, 3),
        245, dtype=np.uint8,
    )
    for column, domain in enumerate(domains, start=1):
        cv2.putText(
            canvas, domain, (column * tile_width + 8, 35),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA,
        )
    lookup: dict[tuple[str, str], np.ndarray] = {}
    for sample in samples:
        lookup.setdefault((sample["domain"], sample["label"]), sample["image"])
    for row, label in enumerate(labels, start=1):
        cv2.putText(
            canvas, label, (10, row * tile_height + 68),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 2, cv2.LINE_AA,
        )
        for column, domain in enumerate(domains, start=1):
            image = lookup[(domain, label)]
            height, width = image.shape[:2]
            scale = min((tile_width - 12) / width, (tile_height - 12) / height)
            resized = cv2.resize(
                image, (max(1, int(width * scale)), max(1, int(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
            y = row * tile_height + (tile_height - resized.shape[0]) // 2
            x = column * tile_width + (tile_width - resized.shape[1]) // 2
            canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), canvas):
        raise RuntimeError(f"无法写入ReID域样本拼图: {output}")
    _validate_visual(output)


def analyze_reid_domain_shift(
    *,
    domains: Iterable[tuple[str, Path, str]],
    reference_domain: str,
    output_dir: Path,
    maximum_per_class: int = 30,
) -> dict[str, Any]:
    """计算域偏移诊断并写出JSON、CSV、PCA图和等身份拼图。"""

    if maximum_per_class < 2:
        raise ValueError("maximum_per_class必须至少为2")
    specifications = list(domains)
    names = [name for name, _, _ in specifications]
    if len(names) < 2 or len(names) != len(set(names)):
        raise ValueError("ReID域名称至少两个且不能重复")
    if reference_domain not in names:
        raise ValueError(f"reference_domain不在域列表中: {reference_domain}")

    all_samples: list[dict[str, Any]] = []
    path_sets: dict[str, set[str]] = {}
    full_counts: dict[str, dict[str, int]] = {}
    for domain, manifest, split in specifications:
        rows = _read_manifest(manifest, split)
        counts: dict[str, int] = defaultdict(int)
        for row in rows:
            counts[row["label"]] += 1
        full_counts[domain] = dict(sorted(counts.items()))
        path_sets[domain] = {str(Path(row["path"]).resolve()) for row in rows}
        for row in _sample_by_class(rows, maximum_per_class):
            feature, image = _feature(Path(row["path"]))
            all_samples.append(
                {
                    "domain": domain,
                    "label": row["label"],
                    "path": str(Path(row["path"]).resolve()),
                    "feature": feature,
                    "image": image,
                }
            )
    label_sets = {
        domain: set(counts) for domain, counts in full_counts.items()
    }
    if len({tuple(sorted(values)) for values in label_sets.values()}) != 1:
        raise RuntimeError(f"ReID各域身份集合不一致: {label_sets}")
    labels = sorted(next(iter(label_sets.values())))

    overlaps = []
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            overlap = path_sets[left] & path_sets[right]
            overlaps.append(
                {"left": left, "right": right, "path_overlap_count": len(overlap)}
            )
    if any(item["path_overlap_count"] > 0 for item in overlaps):
        raise RuntimeError(f"ReID诊断发现跨域路径泄漏: {overlaps}")

    matrix = np.vstack([sample["feature"] for sample in all_samples])
    sample_domains = np.asarray([sample["domain"] for sample in all_samples])
    sample_labels = np.asarray([sample["label"] for sample in all_samples])
    reference_mask = sample_domains == reference_domain
    mean = matrix[reference_mask].mean(axis=0)
    scale = matrix[reference_mask].std(axis=0)
    scale[scale < 1e-8] = 1.0
    standardized = (matrix - mean) / scale

    reference_centroids = {
        label: standardized[reference_mask & (sample_labels == label)].mean(axis=0)
        for label in labels
    }
    domain_metrics = []
    for domain in names:
        mask = sample_domains == domain
        distances = np.stack(
            [
                np.linalg.norm(standardized[mask] - reference_centroids[label], axis=1)
                for label in labels
            ],
            axis=1,
        )
        predictions = np.asarray(labels)[distances.argmin(axis=1)]
        domain_metrics.append(
            {
                "domain": domain,
                "sample_count": int(mask.sum()),
                "nearest_reference_centroid_accuracy": float(
                    np.mean(predictions == sample_labels[mask])
                ),
                "nearest_reference_centroid_macro_accuracy": _macro_accuracy(
                    sample_labels[mask], predictions
                ),
                "mean_feature_distance_to_own_identity_reference": float(
                    np.mean(
                        [
                            np.linalg.norm(value - reference_centroids[label])
                            for value, label in zip(
                                standardized[mask], sample_labels[mask]
                            )
                        ]
                    )
                ),
            }
        )
    identity_separation = _pairwise_centroid_distance(reference_centroids)
    reference_domain_centroid = standardized[reference_mask].mean(axis=0)
    domain_centroid_distances = {
        domain: float(
            np.linalg.norm(
                standardized[sample_domains == domain].mean(axis=0)
                - reference_domain_centroid
            )
        )
        for domain in names
    }

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "reid_domain_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(domain_metrics[0]))
        writer.writeheader()
        writer.writerows(domain_metrics)

    # PCA只用于人类查看域/身份相对分布，不作为模型精度或选模依据。
    coordinates = PCA(n_components=2, random_state=0).fit_transform(standardized)
    figure, axis = plt.subplots(figsize=(12, 8), constrained_layout=True)
    markers = ["o", "^", "s", "D", "P"]
    colors = plt.get_cmap("tab10")
    for domain_index, domain in enumerate(names):
        for label_index, label in enumerate(labels):
            mask = (sample_domains == domain) & (sample_labels == label)
            axis.scatter(
                coordinates[mask, 0], coordinates[mask, 1], s=22, alpha=0.7,
                marker=markers[domain_index % len(markers)],
                color=colors(label_index % 10),
            )
    domain_handles = [
        Line2D(
            [0], [0], marker=markers[index % len(markers)], color="black",
            linestyle="", label=domain,
        )
        for index, domain in enumerate(names)
    ]
    axis.legend(handles=domain_handles, title="domain", loc="best")
    axis.set_title("ReID image-domain diagnostic PCA (color/layout features)")
    axis.set_xlabel("PC1")
    axis.set_ylabel("PC2")
    axis.grid(alpha=0.2)
    pca_path = output_dir / "reid_domain_shift_pca.png"
    figure.savefig(pca_path, dpi=170)
    plt.close(figure)
    _validate_visual(pca_path)
    montage_path = output_dir / "reid_domain_samples_montage.jpg"
    _write_montage(
        samples=all_samples, domains=names, labels=labels, output=montage_path
    )

    ratio_values = [
        distance / identity_separation
        for domain, distance in domain_centroid_distances.items()
        if domain != reference_domain and identity_separation > 0
    ]
    report = {
        "success": True,
        "diagnostic_only": True,
        "not_a_replacement_for_efficientnet_evaluation": True,
        "reference_domain": reference_domain,
        "domains": [
            {"name": name, "manifest": str(path.resolve()), "split": split}
            for name, path, split in specifications
        ],
        "classes": labels,
        "maximum_per_class": maximum_per_class,
        "full_counts": full_counts,
        "sample_count": len(all_samples),
        "path_overlap_checks": overlaps,
        "feature_dimension": int(matrix.shape[1]),
        "reference_identity_centroid_mean_pairwise_distance": identity_separation,
        "domain_centroid_distance_from_reference": domain_centroid_distances,
        "non_reference_domain_shift_to_identity_separation_ratio_mean": (
            float(np.mean(ratio_values)) if ratio_values else 0.0
        ),
        "domain_metrics": domain_metrics,
        "output_files": [str(csv_path), str(pca_path), str(montage_path)],
    }
    report_path = output_dir / "reid_domain_shift_report.json"
    temporary = report_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, report_path)
    return report
