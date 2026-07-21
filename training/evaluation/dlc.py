"""DeepLabCut 姿态网络的独立验证、误差汇总和可视化。

这里不重新实现 DLC 的评价公式，而是调用与官方工程一致的
``deeplabcut.evaluate_network``，再把 DLC 分散在工程目录中的 CSV 和标注图
整理为流水线统一的 JSON、曲线图和样本拼图。这样既保留官方数值口径，也便于
批量运行和自动验收。
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


_METRIC_COLUMNS = (
    "Train error(px)",
    "Test error(px)",
    "Train error with p-cutoff",
    "Test error with p-cutoff",
)


def _latest_combined_result(project_root: Path) -> Path:
    """返回本次工程最新写入的 DLC 汇总表，找不到时立即报错。"""

    candidates = list(project_root.glob("evaluation-results/iteration-*/CombinedEvaluation-results.csv"))
    if not candidates:
        raise RuntimeError(f"DeepLabCut did not write CombinedEvaluation-results.csv: {project_root}")
    return max(candidates, key=lambda path: path.stat().st_mtime_ns)


def _read_metrics(path: Path) -> list[dict[str, Any]]:
    """读取 DLC 汇总表并把带空格的历史列名标准化为可序列化字典。"""

    rows: list[dict[str, Any]] = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for raw in csv.DictReader(handle):
            normalized = {str(key).strip(): value for key, value in raw.items() if key is not None}
            record: dict[str, Any] = {}
            for key, value in normalized.items():
                if key == "":
                    continue
                cleaned = value.strip() if isinstance(value, str) else value
                try:
                    record[key] = float(cleaned)
                except (TypeError, ValueError):
                    record[key] = cleaned
            for metric in _METRIC_COLUMNS:
                value = record.get(metric)
                if not isinstance(value, float) or not math.isfinite(value):
                    raise RuntimeError(f"Invalid DLC metric {metric!r} in {path}: {value!r}")
            rows.append(record)
    if not rows:
        raise RuntimeError(f"DLC evaluation summary is empty: {path}")
    rows.sort(key=lambda row: int(float(row.get("Training iterations:", -1))))
    iterations = [int(float(row.get("Training iterations:", -1))) for row in rows]
    if any(value < 1 for value in iterations) or len(set(iterations)) != len(iterations):
        raise RuntimeError(
            f"DLC evaluation summary has invalid or duplicate iterations: {iterations}"
        )
    return rows


def _metric_figure(rows: list[dict[str, Any]], output: Path) -> None:
    """绘制不同快照的训练/测试像素误差，服务器无需中文字体。"""

    labels = [f"iter {int(row.get('Training iterations:', index))}" for index, row in enumerate(rows)]
    train = [row["Train error(px)"] for row in rows]
    test = [row["Test error(px)"] for row in rows]
    x = np.arange(len(rows), dtype=np.float32)
    width = 0.36
    figure, axis = plt.subplots(figsize=(max(7, len(rows) * 1.2), 5), constrained_layout=True)
    axis.bar(x - width / 2, train, width, label="Train error")
    axis.bar(x + width / 2, test, width, label="Test error")
    axis.set_xticks(x, labels, rotation=35, ha="right")
    axis.set_ylabel("Pixel error (lower is better)")
    axis.set_title("DeepLabCut pose evaluation")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def _labeled_image_montage(evaluation_root: Path, output: Path, limit: int = 20) -> int:
    """把 DLC 生成的逐张标注图压成一张可直接查看的接触表。"""

    images = sorted(evaluation_root.glob("**/LabeledImages_*/*.png"))[:limit]
    if not images:
        raise RuntimeError(f"DLC plotting was requested but no labeled images exist under {evaluation_root}")
    tile_width, tile_height = 320, 260
    tiles: list[np.ndarray] = []
    for path in images:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Cannot decode DLC evaluation image: {path}")
        scale = min(tile_width / image.shape[1], (tile_height - 34) / image.shape[0])
        resized = cv2.resize(
            image,
            (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
        tile = np.zeros((tile_height, tile_width, 3), dtype=np.uint8)
        x0 = (tile_width - resized.shape[1]) // 2
        y0 = 34 + (tile_height - 34 - resized.shape[0]) // 2
        tile[y0 : y0 + resized.shape[0], x0 : x0 + resized.shape[1]] = resized
        split = "Test" if path.name.startswith("Test-") else "Train"
        cv2.putText(
            tile,
            f"{split}: {path.name[:38]}",
            (5, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        tiles.append(tile)
    columns = 5
    blank = np.zeros_like(tiles[0])
    rows = []
    for start in range(0, len(tiles), columns):
        row = tiles[start : start + columns]
        row += [blank] * (columns - len(row))
        rows.append(np.concatenate(row, axis=1))
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), np.concatenate(rows, axis=0)):
        raise RuntimeError(f"Cannot write DLC evaluation montage: {output}")
    return len(images)


def _index_key(value: Any) -> str:
    """兼容 DLC 不同版本在 HDF5 中使用字符串或 MultiIndex 的路径。"""

    if isinstance(value, tuple):
        return "/".join(str(part) for part in value)
    return str(value).replace("\\", "/")


def collected_data_files(config: Path) -> list[Path]:
    """按当前配置的video_sets精确解析内部标签，显式支持目录软链接。

    ``Path.glob('**')``在Python 3.9不会递归进入目录软链接，而相机留出工程为了不复制
    数GB图片恰好使用软链接。这里逐个配置视频映射到同名labeled-data目录；这样既能进入
    软链接，又不会误把同一源工程中的外部camera4标签混入内部valid可视化。
    """

    config = config.resolve()
    payload = yaml.safe_load(config.read_text(encoding="utf-8"))
    video_sets = payload.get("video_sets") if isinstance(payload, dict) else None
    if not isinstance(video_sets, dict) or not video_sets:
        raise RuntimeError(f"DLC config has no video_sets: {config}")
    expected_folders = [Path(str(video)).stem for video in video_sets]
    if len(set(expected_folders)) != len(expected_folders):
        raise RuntimeError(f"DLC video_sets contain duplicate stems: {expected_folders}")
    files: list[Path] = []
    for folder_name in expected_folders:
        folder = config.parent / "labeled-data" / folder_name
        if not folder.is_dir():
            raise RuntimeError(
                f"DLC configured labeled-data directory is missing: {folder}"
            )
        matches = sorted(folder.glob("CollectedData_*.h5"))
        if len(matches) != 1 or not matches[0].is_file() or matches[0].stat().st_size == 0:
            raise RuntimeError(
                f"Expected exactly one non-empty CollectedData H5 for {folder_name}: {matches}"
            )
        files.append(matches[0].resolve())
    return files


def _prediction_montage(
    config: Path,
    project_root: Path,
    evaluation_root: Path,
    output: Path,
    limit: int = 20,
) -> tuple[int, Path, list[Path]]:
    """直接从完整评价 H5 抽样叠加，避免为上万张验证图逐张写 PNG。"""

    prediction_files = sorted(
        evaluation_root.glob("**/*-snapshot-*.h5"), key=lambda path: path.stat().st_mtime_ns
    )
    if not prediction_files:
        raise RuntimeError(f"Cannot find DLC evaluation prediction H5 under {evaluation_root}")
    prediction_path = prediction_files[-1]
    predictions = pd.read_hdf(prediction_path)
    gt_files = collected_data_files(config)
    ground_truth = pd.concat([pd.read_hdf(path) for path in gt_files], axis=0)
    gt_lookup = {_index_key(index): index for index in ground_truth.index}
    common = [index for index in predictions.index if _index_key(index) in gt_lookup]
    if not common:
        raise RuntimeError("DLC prediction H5 and CollectedData H5 have no common images")
    selected = [common[index] for index in np.linspace(0, len(common) - 1, min(limit, len(common)), dtype=int)]
    tiles: list[np.ndarray] = []
    for prediction_index in selected:
        key = _index_key(prediction_index)
        image_path = project_root / key
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Cannot decode DLC evaluation source image: {image_path}")
        pred_row = predictions.loc[prediction_index]
        gt_row = ground_truth.loc[gt_lookup[key]]
        pred_scorer = predictions.columns.get_level_values(0)[0]
        gt_scorer = ground_truth.columns.get_level_values(0)[0]
        bodyparts = sorted(
            set(predictions.columns.get_level_values(1))
            & set(ground_truth.columns.get_level_values(1))
        )
        for bodypart in bodyparts:
            gt_x = float(gt_row[(gt_scorer, bodypart, "x")])
            gt_y = float(gt_row[(gt_scorer, bodypart, "y")])
            pred_x = float(pred_row[(pred_scorer, bodypart, "x")])
            pred_y = float(pred_row[(pred_scorer, bodypart, "y")])
            if np.isfinite([gt_x, gt_y]).all():
                cv2.circle(image, (round(gt_x), round(gt_y)), 3, (30, 230, 30), -1)
            if np.isfinite([pred_x, pred_y]).all():
                cv2.drawMarker(
                    image,
                    (round(pred_x), round(pred_y)),
                    (230, 30, 230),
                    cv2.MARKER_CROSS,
                    8,
                    2,
                )
        cv2.rectangle(image, (0, 0), (image.shape[1], 28), (0, 0, 0), -1)
        cv2.putText(
            image,
            "GT green dots / prediction magenta crosses",
            (5, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        tiles.append(image)
    tile_width, tile_height = 320, 260
    normalized = []
    for image in tiles:
        scale = min(tile_width / image.shape[1], tile_height / image.shape[0])
        resized = cv2.resize(image, (int(image.shape[1] * scale), int(image.shape[0] * scale)))
        tile = np.zeros((tile_height, tile_width, 3), dtype=np.uint8)
        y0, x0 = (tile_height - resized.shape[0]) // 2, (tile_width - resized.shape[1]) // 2
        tile[y0 : y0 + resized.shape[0], x0 : x0 + resized.shape[1]] = resized
        normalized.append(tile)
    columns = 5
    blank = np.zeros_like(normalized[0])
    rows = []
    for start in range(0, len(normalized), columns):
        row = normalized[start : start + columns]
        row += [blank] * (columns - len(row))
        rows.append(np.concatenate(row, axis=1))
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), np.concatenate(rows, axis=0)):
        raise RuntimeError(f"Cannot write DLC prediction montage: {output}")
    return len(selected), prediction_path, gt_files


def evaluate_dlc(
    *,
    config: Path,
    output_root: Path,
    shuffle: int,
    training_set_index: int,
    gpu: int,
    plot_all_labeled_images: bool = False,
) -> dict[str, Any]:
    """在 GPU 上执行 DLC 官方评价，并生成统一的机器/人可读产物。"""

    config = config.resolve()
    if not config.is_file():
        raise FileNotFoundError(config)

    # 延迟导入避免仅查看帮助或解析报告时无谓初始化 TensorFlow。
    import deeplabcut
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    if gpu >= len(gpus):
        raise RuntimeError(f"Requested GPU {gpu}, available devices: {gpus}")
    deeplabcut.evaluate_network(
        str(config),
        Shuffles=[shuffle],
        trainingsetindex=training_set_index,
        plotting=plot_all_labeled_images,
        show_errors=True,
        gputouse=gpu,
    )
    combined = _latest_combined_result(config.parent)
    rows = _read_metrics(combined)
    output_root.mkdir(parents=True, exist_ok=True)
    figure = output_root / "dlc_pose_pixel_error.png"
    montage = output_root / "dlc_labeled_samples.jpg"
    _metric_figure(rows, figure)
    if plot_all_labeled_images:
        image_count = _labeled_image_montage(combined.parent, montage)
        prediction_h5 = None
        ground_truth_h5_files: list[Path] = []
    else:
        image_count, prediction_h5, ground_truth_h5_files = _prediction_montage(
            config, config.parent, combined.parent, montage
        )
    latest = rows[-1]
    summary = {
        "success": True,
        "evaluation_method": "deeplabcut.evaluate_network",
        "config": str(config),
        "shuffle": shuffle,
        "training_set_index": training_set_index,
        "gpu_index": gpu,
        "gpu_devices": [device.name for device in gpus],
        "combined_result_csv": str(combined),
        "evaluation_prediction_h5": str(prediction_h5) if prediction_h5 else None,
        "ground_truth_h5_files": [str(path) for path in ground_truth_h5_files],
        "plot_all_labeled_images": plot_all_labeled_images,
        "evaluated_snapshot_count": len(rows),
        "latest_metrics": latest,
        "all_metrics": rows,
        "labeled_visualization_count": image_count,
        "output_files": [figure.name, montage.name],
    }
    (output_root / "evaluation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
