"""PAIR-R24M 监督聚类纯度评价。

本模块忠实复现作者 ``SBeA_mapper/figs/fig4_V3.m`` 中的监督验证部分：

* 每个社会行为片段先按官方的 ``1:4:end`` 规则对标签降采样；
* MATLAB 的闭区间 ``start_idx:end_idx`` 在 Python 中转换成 ``[start-1:end]``；
* 每个行为簇内使用标签众数作为预测类别，纯度为众数计数除以簇内样本数；
* 不存在的“数据集-簇”组合保留为 ``-1``，不能当成零纯度；
* 下层405簇的直方图按数据集逐行归一化，再统计跨数据集均值和标准差。

所有输入文件的 SHA-256、形状和标签文件集合都会进入报告，便于公开结果与自定义数据
复现时审计。这里的 purity 是作者论文公式中的 cluster purity，不是 accuracy 或 ARI。
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from xml.etree import ElementTree as ET

import matplotlib
import numpy as np
from scipy.io import loadmat

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


MATLAB_SHEET_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def sha256_file(path: Path) -> str:
    """分块计算文件哈希，避免把大 MAT 文件一次性读入内存。"""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _scalar_string(value: Any) -> str:
    array = np.asarray(value).reshape(-1)
    if array.size != 1:
        raise ValueError(f"MAT 字符串字段不是标量: shape={array.shape}")
    return str(array[0])


def _integer_vector(value: Any, *, name: str) -> np.ndarray:
    array = np.asarray(value).reshape(-1)
    if array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} 为空或包含非有限值")
    rounded = np.rint(array).astype(np.int64)
    if not np.allclose(array, rounded):
        raise ValueError(f"{name} 必须是整数边界: {array[:8]}")
    return rounded


@dataclass(frozen=True)
class PairR24MData:
    """公开 PAIR-R24M 片段表及两个官方聚类边界。"""

    sample_names: np.ndarray
    start_end: np.ndarray
    upper_labels: np.ndarray
    lower_labels: np.ndarray
    source_path: Path
    source_sha256: str

    @property
    def sample_count(self) -> int:
        return int(self.sample_names.size)


def load_pairr24m_data_sample_cell(path: Path) -> PairR24MData:
    """读取作者公开 ``data_sample_cell``，并验证其9列结构。"""

    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    loaded = loadmat(path, squeeze_me=False, struct_as_record=False)
    if "data_sample_cell" not in loaded:
        raise KeyError(f"缺少 data_sample_cell: {path}")
    cell = np.asarray(loaded["data_sample_cell"], dtype=object)
    if cell.ndim != 2 or cell.shape[1] < 8:
        raise ValueError(f"data_sample_cell 需要至少8列，实际 {cell.shape}")

    sample_names: list[str] = []
    start_end: list[tuple[int, int]] = []
    upper: list[int] = []
    lower: list[int] = []
    for row_index in range(cell.shape[0]):
        sample_names.append(_scalar_string(cell[row_index, 2]))
        bounds = _integer_vector(cell[row_index, 1], name=f"第{row_index + 1}行时间边界")
        if bounds.size < 2 or bounds[0] < 1 or bounds[1] < bounds[0]:
            raise ValueError(f"第{row_index + 1}行时间边界非法: {bounds}")
        class_labels = _integer_vector(cell[row_index, 7], name=f"第{row_index + 1}行聚类标签")
        if class_labels.size < 2:
            raise ValueError(f"第{row_index + 1}行聚类标签缺少上下边界")
        start_end.append((int(bounds[0]), int(bounds[1])))
        upper.append(int(class_labels[0]))
        lower.append(int(class_labels[1]))

    names_array = np.asarray(sample_names, dtype=object)
    if len(set(sample_names)) != 26:
        raise ValueError(f"官方 PAIR-R24M 应有26个数据集，实际 {len(set(sample_names))}")
    start_array = np.asarray(start_end, dtype=np.int64)
    upper_array = np.asarray(upper, dtype=np.int64)
    lower_array = np.asarray(lower, dtype=np.int64)
    if sorted(np.unique(upper_array).tolist()) != list(range(1, 15)):
        raise ValueError(f"上层边界应为1..14，实际 {np.unique(upper_array)}")
    if sorted(np.unique(lower_array).tolist()) != list(range(1, 406)):
        raise ValueError(f"下层边界应为1..405，实际范围 {np.unique(lower_array)[:10]}")
    return PairR24MData(
        sample_names=names_array,
        start_end=start_array,
        upper_labels=upper_array,
        lower_labels=lower_array,
        source_path=path,
        source_sha256=sha256_file(path),
    )


def _label_key_from_sample_name(sample_name: str) -> str:
    """复现 MATLAB ``split(name,'_'); dataname=splname{3}``。"""

    tokens = sample_name.split("_")
    if len(tokens) < 3 or not tokens[2].strip():
        raise ValueError(f"无法从片段名提取官方标签文件名: {sample_name}")
    return tokens[2]


def load_downsampled_labels(
    label_dir: Path,
    *,
    variable_name: str,
    label_stride: int = 4,
    expected_keys: Iterable[str] | None = None,
) -> dict[str, np.ndarray]:
    """读取一个标签目录并执行作者的 ``1:4:end`` 降采样。"""

    label_dir = Path(label_dir).resolve()
    if not label_dir.is_dir():
        raise NotADirectoryError(label_dir)
    if label_stride < 1:
        raise ValueError("label_stride 必须为正整数")
    files = sorted(label_dir.glob("*.mat"))
    if not files:
        raise FileNotFoundError(f"没有找到标签 MAT: {label_dir}")
    labels: dict[str, np.ndarray] = {}
    for path in files:
        loaded = loadmat(path, squeeze_me=True)
        if variable_name not in loaded:
            raise KeyError(f"{path} 缺少变量 {variable_name}")
        values = np.asarray(loaded[variable_name]).reshape(-1).astype(np.float64)
        if values.size == 0:
            raise ValueError(f"标签为空: {path}")
        # MATLAB 1:4:end 对一维数组对应 Python 的 0::4。
        labels[path.stem] = values[::label_stride]
    if expected_keys is not None:
        expected = set(expected_keys)
        actual = set(labels)
        if actual != expected:
            raise ValueError(
                f"标签文件集合不一致: 缺失={sorted(expected - actual)[:8]}, "
                f"多余={sorted(actual - expected)[:8]}"
            )
    return labels


def segment_majority_labels(
    data: PairR24MData,
    labels: Mapping[str, np.ndarray],
) -> np.ndarray:
    """按官方片段边界计算每段标签众数，NaN 先按作者代码归零。"""

    output = np.zeros(data.sample_count, dtype=np.int64)
    for index, (sample_name, (start, end)) in enumerate(
        zip(data.sample_names.tolist(), data.start_end.tolist())
    ):
        key = _label_key_from_sample_name(str(sample_name))
        if key not in labels:
            raise KeyError(f"缺少片段对应标签文件: {key}")
        values = np.asarray(labels[key], dtype=np.float64)
        if end > values.size:
            raise ValueError(
                f"第{index + 1}段结束帧{end}超过标签长度{values.size}: {sample_name}"
            )
        segment = values[start - 1 : end].copy()
        segment[np.isnan(segment)] = 0.0
        segment = segment[np.isfinite(segment)]
        if segment.size == 0:
            output[index] = 0
            continue
        values_unique, counts = np.unique(segment, return_counts=True)
        # np.unique 已升序，argmax 在并列时选择最小标签，等价 MATLAB mode。
        output[index] = int(values_unique[int(np.argmax(counts))])
    return output


def _purity_for_cluster(values: np.ndarray) -> float:
    if values.size == 0:
        return -1.0
    _, counts = np.unique(values, return_counts=True)
    return float(np.max(counts) / values.size)


def cluster_purity_table(
    data: PairR24MData,
    segment_labels: np.ndarray,
    *,
    boundary: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 ``(数据集名, 簇编号, purity[数据集,簇])``。"""

    labels = np.asarray(segment_labels, dtype=np.int64).reshape(-1)
    if labels.size != data.sample_count:
        raise ValueError(f"片段标签数量不匹配: {labels.size} != {data.sample_count}")
    if boundary == "upper":
        cluster_labels = data.upper_labels
        expected = np.arange(1, 15, dtype=np.int64)
    elif boundary == "lower":
        cluster_labels = data.lower_labels
        expected = np.arange(1, 406, dtype=np.int64)
    else:
        raise ValueError("boundary 必须为 upper 或 lower")

    dataset_names = np.asarray(sorted(set(data.sample_names.tolist())), dtype=object)
    purity = np.full((dataset_names.size, expected.size), -1.0, dtype=np.float64)
    for row, name in enumerate(dataset_names.tolist()):
        dataset_mask = data.sample_names == name
        for column, cluster in enumerate(expected.tolist()):
            values = labels[dataset_mask & (cluster_labels == cluster)]
            purity[row, column] = _purity_for_cluster(values)
    return dataset_names, expected, purity


def _valid_values(purity: np.ndarray) -> np.ndarray:
    values = np.asarray(purity, dtype=np.float64)
    return values[np.isfinite(values) & (values >= 0.0)]


def lower_purity_histogram(
    purity: np.ndarray,
    *,
    bin_width: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """复现 MATLAB 的逐数据集归一化下层纯度直方图。"""

    if not 0 < bin_width <= 1:
        raise ValueError("bin_width 必须在(0,1]内")
    bin_count = int(round(1.0 / bin_width))
    if not math.isclose(bin_count * bin_width, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("bin_width 必须能整除1，例如0.05")
    edges = np.linspace(0.0, 1.0, bin_count + 1)
    histogram = np.zeros((purity.shape[0], bin_count), dtype=np.float64)
    for row, values in enumerate(np.asarray(purity)):
        valid = _valid_values(values)
        if valid.size:
            counts, _ = np.histogram(valid, bins=edges)
            histogram[row] = counts / valid.size
    return edges, histogram.mean(axis=0), histogram.std(axis=0, ddof=1)


def read_official_cluster_purity_sheet(path: Path) -> np.ndarray:
    """只读提取 Nature Fig.4 工作簿的 Cluster_purity sheet。

    使用标准库读取 XLSX 内部 XML，仅用于审计，不会改写作者工作簿，也不依赖
    openpyxl/pandas。工作簿的该 sheet 是26×405的下层纯度矩阵。
    """

    path = Path(path).resolve()
    with zipfile.ZipFile(path) as archive:
        root = ET.fromstring(archive.read("xl/worksheets/sheet4.xml"))
        rows: list[list[float]] = []
        for row in root.findall(".//m:sheetData/m:row", MATLAB_SHEET_NS):
            values: list[float] = []
            for cell in row.findall("m:c", MATLAB_SHEET_NS):
                value = cell.find("m:v", MATLAB_SHEET_NS)
                values.append(float(value.text) if value is not None else float("nan"))
            rows.append(values)
    matrix = np.asarray(rows, dtype=np.float64)
    if matrix.shape != (26, 405):
        raise ValueError(f"官方 Cluster_purity 应为26×405，实际 {matrix.shape}")
    return matrix


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _write_purity_csv(path: Path, names: Sequence[str], clusters: np.ndarray, purity: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset"] + [f"cluster_{int(cluster):03d}" for cluster in clusters])
        for name, row in zip(names, purity):
            writer.writerow([name] + [f"{value:.12g}" for value in row])


def _write_histogram_csv(path: Path, edges: np.ndarray, mean: np.ndarray, std: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["bin_left", "bin_right", "mean_probability", "std_probability"])
        writer.writerows(
            (f"{left:.12g}", f"{right:.12g}", f"{avg:.12g}", f"{spread:.12g}")
            for left, right, avg, spread in zip(edges[:-1], edges[1:], mean, std)
        )


def _plot_overview(
    path: Path,
    *,
    upper_column_mean: np.ndarray,
    upper_column_std: np.ndarray,
    lower_edges: np.ndarray,
    lower_hist_mean: np.ndarray,
    lower_hist_std: np.ndarray,
    lower_threshold: float,
    report_title: str,
) -> None:
    figure = plt.figure(figsize=(16, 9), constrained_layout=True)
    grid = figure.add_gridspec(2, 2, height_ratios=[1.05, 1.0])
    axis = figure.add_subplot(grid[0, :])
    indices = np.arange(1, upper_column_mean.size + 1)
    axis.bar(indices, upper_column_mean, color="#4C78A8", alpha=0.9)
    axis.errorbar(indices, upper_column_mean, yerr=upper_column_std, fmt="none", ecolor="#222222", capsize=3)
    # 服务器可能没有中文字体；图中使用稳定的 ASCII 标签，详细中文说明写入 JSON/文档。
    axis.axhline(0.77, color="#E45756", linestyle="--", linewidth=1.4, label="Paper mean 0.77")
    axis.set_ylim(0.0, 1.15)
    axis.set_xlabel("Upper behavior cluster (1-14)")
    axis.set_ylabel("Cluster purity across datasets")
    axis.set_title("PAIR-R24M upper-bound purity: mean +/- SD")
    axis.grid(axis="y", alpha=0.22)
    axis.legend(loc="lower right")

    axis = figure.add_subplot(grid[1, 0])
    centres = (lower_edges[:-1] + lower_edges[1:]) / 2.0
    axis.bar(centres, lower_hist_mean, width=np.diff(lower_edges), align="center", color="#72B7B2", edgecolor="white")
    axis.errorbar(centres, lower_hist_mean, yerr=lower_hist_std, fmt="none", ecolor="#222222", capsize=2, linewidth=0.8)
    axis.axvline(lower_threshold, color="#E45756", linestyle="--", linewidth=1.2, label=f"Threshold {lower_threshold:.2f}")
    axis.set_xlim(0.0, 1.0)
    axis.set_xlabel("Lower-bound purity")
    axis.set_ylabel("Per-dataset normalized probability")
    axis.set_title("Lower-bound 405-cluster purity distribution")
    axis.grid(axis="y", alpha=0.22)
    axis.legend(loc="upper left")

    axis = figure.add_subplot(grid[1, 1])
    axis.axis("off")
    axis.text(0.02, 0.95, report_title, va="top", fontsize=12, fontweight="bold")
    axis.text(
        0.02,
        0.77,
        "Definition: CP = |P intersect Q| / |P union Q|\n"
        "Majority label per dataset-cluster; empty cells are -1.\n"
        "Lower histogram is normalized per dataset before aggregation.",
        va="top",
        fontsize=10,
        linespacing=1.55,
    )
    figure.savefig(path, dpi=180)
    plt.close(figure)


def evaluate_pairr24m_purity(
    *,
    data_sample_cell_path: Path,
    social_labels_dir: Path,
    sub_social_labels_dir: Path,
    output_dir: Path,
    source_data_xlsx: Path | None = None,
    label_stride: int = 4,
    lower_histogram_bin_width: float = 0.05,
    lower_high_purity_threshold: float = 0.95,
) -> dict[str, Any]:
    """运行完整监督评价，输出可审计表格、JSON和PNG。"""

    if not 0.0 <= lower_high_purity_threshold <= 1.0:
        raise ValueError("lower_high_purity_threshold 必须在[0,1]内")
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    data = load_pairr24m_data_sample_cell(Path(data_sample_cell_path))
    expected_keys = {_label_key_from_sample_name(str(name)) for name in data.sample_names.tolist()}
    social = load_downsampled_labels(
        Path(social_labels_dir),
        variable_name="social_labels",
        label_stride=label_stride,
        expected_keys=expected_keys,
    )
    sub = load_downsampled_labels(
        Path(sub_social_labels_dir),
        variable_name="sub_social_labels",
        label_stride=label_stride,
        expected_keys=expected_keys,
    )
    social_segment = segment_majority_labels(data, social)
    sub_segment = segment_majority_labels(data, sub)
    names, upper_clusters, social_upper = cluster_purity_table(data, social_segment, boundary="upper")
    _, lower_clusters, social_lower = cluster_purity_table(data, social_segment, boundary="lower")
    _, _, sub_upper = cluster_purity_table(data, sub_segment, boundary="upper")
    _, _, sub_lower = cluster_purity_table(data, sub_segment, boundary="lower")

    lower_edges, lower_hist_mean, lower_hist_std = lower_purity_histogram(
        sub_lower, bin_width=lower_histogram_bin_width
    )
    upper_column_mean = np.nanmean(np.where(social_upper < 0, np.nan, social_upper), axis=0)
    upper_column_std = np.nanstd(np.where(social_upper < 0, np.nan, social_upper), axis=0, ddof=1)
    upper_cell_values = _valid_values(social_upper)
    lower_cell_values = _valid_values(sub_lower)
    high_bin_index = int(np.searchsorted(lower_edges, lower_high_purity_threshold, side="right") - 1)
    high_bin_index = min(max(high_bin_index, 0), lower_hist_mean.size - 1)
    quality_checks = [
        {
            "name": "paper_upper_mean_rounded_to_0_77",
            "measured": float(np.mean(upper_column_mean)),
            "target": 0.77,
            "note": "论文正文四舍五入到两位；报告同时保留14列原始均值。",
        },
        {
            "name": "paper_upper_sd_rounded_to_0_16",
            "measured": float(np.std(upper_column_mean, ddof=1)),
            "target": 0.16,
            "note": "标准差在14个上层簇列均值之间统计。",
        },
        {
            "name": "source_lower_sheet_exact_match",
            "measured": None,
            "target": True,
            "passed": None,
        },
    ]
    report: dict[str, Any] = {
        "execution_completed": True,
        "method": "official_fig4_V3_cluster_purity",
        "formula": "CP = |P intersect Q| / |P union Q|; implementation equals majority_label_count / cluster_count",
        "data_sample_cell": {
            "path": str(data.source_path),
            "sha256": data.source_sha256,
            "sample_count": data.sample_count,
            "dataset_count": int(len(np.unique(data.sample_names))),
            "shape": [data.sample_count, 9],
        },
        "label_protocol": {
            "stride": label_stride,
            "nan_replaced_by": 0,
            "segment_bounds": "MATLAB 1-based inclusive converted to Python [start-1:end]",
            "mode_tie_break": "smallest label, matching MATLAB mode",
        },
        "social_segment_label_counts": {
            str(int(label)): int(count)
            for label, count in zip(*np.unique(social_segment, return_counts=True))
        },
        "sub_segment_label_count": int(np.unique(sub_segment).size),
        "upper_social": {
            "cluster_count": 14,
            "dataset_counts_per_cluster": np.sum(social_upper >= 0, axis=0).astype(int).tolist(),
            "cluster_column_means": upper_column_mean.tolist(),
            "cluster_column_stds": upper_column_std.tolist(),
            "paper_style_mean": float(np.mean(upper_column_mean)),
            "paper_style_std": float(np.std(upper_column_mean, ddof=1)),
            "all_dataset_cluster_cells_mean": float(np.mean(upper_cell_values)),
            "all_dataset_cluster_cells_std": float(np.std(upper_cell_values, ddof=1)),
        },
        "lower_sub": {
            "cluster_count": 405,
            "valid_cell_count": int(lower_cell_values.size),
            "all_dataset_cluster_cells_mean": float(np.mean(lower_cell_values)),
            "all_dataset_cluster_cells_std": float(np.std(lower_cell_values, ddof=1)),
            "histogram_bin_width": lower_histogram_bin_width,
            "histogram_edges": lower_edges.tolist(),
            "histogram_mean": lower_hist_mean.tolist(),
            "histogram_std": lower_hist_std.tolist(),
            "probability_at_or_above_threshold": float(lower_hist_mean[high_bin_index]),
            "high_purity_threshold": lower_high_purity_threshold,
        },
        "quality_checks": quality_checks,
        "source_data_xlsx": None,
    }

    if source_data_xlsx is not None:
        source_path = Path(source_data_xlsx).resolve()
        source_matrix = read_official_cluster_purity_sheet(source_path)
        comparison = np.where(
            (sub_lower >= 0) & (source_matrix >= 0), sub_lower - source_matrix, np.nan
        )
        exact = bool(np.nanmax(np.abs(comparison)) <= 1e-12)
        report["source_data_xlsx"] = {
            "path": str(source_path),
            "sha256": sha256_file(source_path),
            "sheet": "Cluster_purity",
            "shape": list(source_matrix.shape),
            "exact_match": exact,
            "max_abs_error": float(np.nanmax(np.abs(comparison))),
        }
        quality_checks[-1]["measured"] = exact
        quality_checks[-1]["passed"] = exact

    upper_csv = output_dir / "pairr24m_upper_social_purity.csv"
    lower_social_csv = output_dir / "pairr24m_lower_social_purity.csv"
    upper_sub_csv = output_dir / "pairr24m_upper_sub_purity.csv"
    lower_sub_csv = output_dir / "pairr24m_lower_sub_purity.csv"
    histogram_csv = output_dir / "pairr24m_lower_sub_purity_histogram.csv"
    _write_purity_csv(upper_csv, names.tolist(), upper_clusters, social_upper)
    _write_purity_csv(lower_social_csv, names.tolist(), lower_clusters, social_lower)
    _write_purity_csv(upper_sub_csv, names.tolist(), upper_clusters, sub_upper)
    _write_purity_csv(lower_sub_csv, names.tolist(), lower_clusters, sub_lower)
    _write_histogram_csv(histogram_csv, lower_edges, lower_hist_mean, lower_hist_std)
    overview = output_dir / "pairr24m_purity_overview.png"
    _plot_overview(
        overview,
        upper_column_mean=upper_column_mean,
        upper_column_std=upper_column_std,
        lower_edges=lower_edges,
        lower_hist_mean=lower_hist_mean,
        lower_hist_std=lower_hist_std,
        lower_threshold=lower_high_purity_threshold,
        report_title="PAIR-R24M / Fig.4 supervised purity audit",
    )
    if not overview.is_file() or overview.stat().st_size < 1024:
        raise RuntimeError(f"纯度总览图未生成或过小: {overview}")
    report["output_files"] = [
        str(upper_csv),
        str(lower_social_csv),
        str(upper_sub_csv),
        str(lower_sub_csv),
        str(histogram_csv),
        str(overview),
        str(output_dir / "pairr24m_purity_summary.json"),
    ]
    _atomic_json(output_dir / "pairr24m_purity_summary.json", report)
    return report
