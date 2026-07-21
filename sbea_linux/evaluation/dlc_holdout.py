"""DeepLabCut 外部相机留出集的指标、质量门禁和可视化。"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import cv2
import matplotlib
import numpy as np
import pandas as pd

from sbea_linux.inference.dlc_tensorflow import predict_dlc_crop_images

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def _sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _index_key(value: Any) -> str:
    if isinstance(value, tuple):
        return "/".join(str(part) for part in value)
    return str(value).replace("\\", "/")


def read_dlc_ground_truth(
    *, label_h5: Path, source_project_root: Path
) -> tuple[list[Path], list[str], np.ndarray, list[str]]:
    """读取留出相机标签，返回图片路径、关键点名、坐标和相对索引。"""

    label_h5 = label_h5.resolve()
    source_project_root = source_project_root.resolve()
    table = pd.read_hdf(label_h5)
    if table.empty or table.columns.nlevels != 3:
        raise RuntimeError(f"Malformed DLC holdout labels: {label_h5}")
    scorers = list(dict.fromkeys(map(str, table.columns.get_level_values(0))))
    bodyparts = list(dict.fromkeys(map(str, table.columns.get_level_values(1))))
    if len(scorers) != 1 or not bodyparts:
        raise RuntimeError(f"Expected one scorer and non-empty bodyparts: {label_h5}")
    scorer = scorers[0]
    ground_truth = np.full((len(table), len(bodyparts), 2), np.nan, dtype=np.float64)
    for keypoint, name in enumerate(bodyparts):
        for coordinate, axis in enumerate(("x", "y")):
            column = (scorer, name, axis)
            if column not in table.columns:
                raise RuntimeError(f"Missing label column {column} in {label_h5}")
            ground_truth[:, keypoint, coordinate] = table[column].to_numpy(dtype=np.float64)
    keys = [_index_key(index) for index in table.index]
    image_paths = [source_project_root / key for key in keys]
    missing = [str(path) for path in image_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} holdout images, first={missing[:3]}")
    return image_paths, bodyparts, ground_truth, keys


def calculate_pose_metrics(
    *,
    ground_truth: np.ndarray,
    predictions: np.ndarray,
    keypoint_names: Sequence[str],
    pcutoff: float,
) -> tuple[dict[str, Any], np.ndarray]:
    """计算 DLC 欧氏像素误差、PCK和置信度覆盖率。

    低置信预测不会从原始误差中消失；``pcutoff``误差必须与覆盖率同时解读，从而避免模型
    通过降低置信度获得虚假的低误差。
    """

    ground_truth = np.asarray(ground_truth, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    names = list(map(str, keypoint_names))
    if ground_truth.ndim != 3 or ground_truth.shape[-1] != 2:
        raise ValueError("ground_truth must have shape (image,keypoint,2)")
    if predictions.shape != ground_truth.shape[:2] + (3,):
        raise ValueError("predictions must have shape (image,keypoint,3)")
    if len(names) != ground_truth.shape[1]:
        raise ValueError("keypoint_names length differs from arrays")
    if not 0 <= pcutoff <= 1:
        raise ValueError("pcutoff must be within [0,1]")
    if not np.isfinite(predictions).all():
        raise RuntimeError("DLC predictions contain non-finite values")
    valid = np.isfinite(ground_truth).all(axis=-1)
    if not np.any(valid):
        raise RuntimeError("DLC holdout labels contain no finite keypoints")
    errors = np.linalg.norm(predictions[..., :2] - ground_truth, axis=-1)
    valid_errors = errors[valid]
    confident = predictions[..., 2] >= pcutoff
    confident_valid = valid & confident
    per_keypoint: list[dict[str, Any]] = []
    for keypoint, name in enumerate(names):
        selected = valid[:, keypoint]
        selected_errors = errors[:, keypoint][selected]
        selected_confident = confident[:, keypoint][selected]
        confident_errors = selected_errors[selected_confident]
        if not len(selected_errors):
            record = {
                "keypoint": name,
                "valid_count": 0,
                "mean_error_px": None,
                "median_error_px": None,
                "p90_error_px": None,
                "pcutoff_coverage": None,
                "pcutoff_mean_error_px": None,
            }
        else:
            record = {
                "keypoint": name,
                "valid_count": int(len(selected_errors)),
                "mean_error_px": float(np.mean(selected_errors)),
                "median_error_px": float(np.median(selected_errors)),
                "p90_error_px": float(np.percentile(selected_errors, 90)),
                "pcutoff_coverage": float(np.mean(selected_confident)),
                "pcutoff_mean_error_px": (
                    float(np.mean(confident_errors)) if len(confident_errors) else None
                ),
            }
        per_keypoint.append(record)
    confident_errors = errors[confident_valid]
    metrics = {
        "image_count": int(ground_truth.shape[0]),
        "keypoint_count": int(ground_truth.shape[1]),
        "valid_label_count": int(valid.sum()),
        "missing_label_count": int((~valid).sum()),
        "mean_error_px": float(np.mean(valid_errors)),
        "median_error_px": float(np.median(valid_errors)),
        "rmse_px": float(np.sqrt(np.mean(np.square(valid_errors)))),
        "p90_error_px": float(np.percentile(valid_errors, 90)),
        "p95_error_px": float(np.percentile(valid_errors, 95)),
        "maximum_error_px": float(np.max(valid_errors)),
        "pck_5px": float(np.mean(valid_errors <= 5)),
        "pck_10px": float(np.mean(valid_errors <= 10)),
        "pck_20px": float(np.mean(valid_errors <= 20)),
        "pcutoff": pcutoff,
        "pcutoff_coverage": float(confident_valid.sum() / valid.sum()),
        "pcutoff_mean_error_px": (
            float(np.mean(confident_errors)) if len(confident_errors) else None
        ),
        "per_keypoint": per_keypoint,
    }
    return metrics, errors


def _write_prediction_csv(
    *, output: Path, keys: Sequence[str], names: Sequence[str], predictions: np.ndarray
) -> None:
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["relative_image", "keypoint", "x", "y", "likelihood"])
        for image_index, key in enumerate(keys):
            for keypoint, name in enumerate(names):
                writer.writerow([key, name, *predictions[image_index, keypoint].tolist()])


def _write_keypoint_csv(output: Path, records: Sequence[dict[str, Any]]) -> None:
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def _write_error_figure(
    *, errors: np.ndarray, valid: np.ndarray, metrics: dict[str, Any], output: Path
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    axes[0].hist(errors[valid], bins=80, color="#4472c4", alpha=0.9)
    axes[0].axvline(metrics["mean_error_px"], color="red", linestyle="--", label="mean")
    axes[0].set_xlabel("Euclidean error (px)")
    axes[0].set_ylabel("Labeled keypoints")
    axes[0].set_title("External camera holdout error")
    axes[0].legend()
    records = metrics["per_keypoint"]
    axes[1].bar(
        np.arange(len(records)),
        [record["mean_error_px"] for record in records],
        color="#70ad47",
    )
    axes[1].set_xticks(
        np.arange(len(records)), [record["keypoint"] for record in records], rotation=65, ha="right"
    )
    axes[1].set_ylabel("Mean error (px)")
    axes[1].set_title("Per-keypoint error")
    axes[1].grid(axis="y", alpha=0.25)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def _write_overlay_montage(
    *,
    image_paths: Sequence[Path],
    ground_truth: np.ndarray,
    predictions: np.ndarray,
    errors: np.ndarray,
    output: Path,
    limit: int = 20,
) -> int:
    """同时展示均匀样本和最差样本，避免只挑选效果好的帧。"""

    valid = np.isfinite(ground_truth).all(axis=-1)
    image_mean = np.asarray(
        [np.mean(errors[index][valid[index]]) if np.any(valid[index]) else -1 for index in range(len(errors))]
    )
    half = max(1, limit // 2)
    uniform = np.linspace(0, len(image_paths) - 1, min(half, len(image_paths)), dtype=int)
    worst = np.argsort(image_mean)[-min(half, len(image_paths)) :][::-1]
    selected = list(dict.fromkeys([*uniform.tolist(), *worst.tolist()]))[:limit]
    tiles: list[np.ndarray] = []
    for index in selected:
        image = cv2.imread(str(image_paths[index]), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Cannot decode holdout visualization image: {image_paths[index]}")
        for keypoint in range(ground_truth.shape[1]):
            if not valid[index, keypoint]:
                continue
            gt = tuple(np.round(ground_truth[index, keypoint]).astype(int))
            pred = tuple(np.round(predictions[index, keypoint, :2]).astype(int))
            cv2.circle(image, gt, 3, (30, 230, 30), -1)
            cv2.drawMarker(image, pred, (230, 30, 230), cv2.MARKER_CROSS, 8, 2)
            cv2.line(image, gt, pred, (30, 30, 230), 1, cv2.LINE_AA)
        cv2.rectangle(image, (0, 0), (image.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(
            image,
            f"#{index} mean={image_mean[index]:.2f}px | GT green / pred magenta",
            (5, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        tiles.append(image)
    tile_width, tile_height, columns = 320, 260, 5
    normalized = []
    for image in tiles:
        scale = min(tile_width / image.shape[1], tile_height / image.shape[0])
        resized = cv2.resize(
            image, (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale)))
        )
        tile = np.zeros((tile_height, tile_width, 3), dtype=np.uint8)
        y0, x0 = (tile_height - resized.shape[0]) // 2, (tile_width - resized.shape[1]) // 2
        tile[y0 : y0 + resized.shape[0], x0 : x0 + resized.shape[1]] = resized
        normalized.append(tile)
    blank = np.zeros_like(normalized[0])
    rows = []
    for start in range(0, len(normalized), columns):
        row = normalized[start : start + columns]
        row += [blank] * (columns - len(row))
        rows.append(np.concatenate(row, axis=1))
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), np.concatenate(rows, axis=0)):
        raise RuntimeError(f"Cannot write DLC holdout montage: {output}")
    return len(tiles)


def evaluate_dlc_camera_holdout(
    *,
    checkpoint_prefix: Path,
    label_h5: Path,
    source_project_root: Path,
    output_root: Path,
    gpu: int = 0,
    crop_size: int = 320,
    locref_stdev: float = 7.2801,
    pcutoff: float = 0.6,
    maximum_mean_error_px: float | None = None,
) -> dict[str, Any]:
    """执行完整外部留出评价并写出机器/人可读产物。"""

    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    image_paths, names, ground_truth, keys = read_dlc_ground_truth(
        label_h5=label_h5, source_project_root=source_project_root
    )
    predictions, runtime = predict_dlc_crop_images(
        checkpoint_prefix=checkpoint_prefix,
        image_paths=image_paths,
        keypoint_count=len(names),
        crop_size=crop_size,
        locref_stdev=locref_stdev,
        gpu=gpu,
    )
    metrics, errors = calculate_pose_metrics(
        ground_truth=ground_truth,
        predictions=predictions,
        keypoint_names=names,
        pcutoff=pcutoff,
    )
    valid = np.isfinite(ground_truth).all(axis=-1)
    npz = output_root / "dlc_camera_holdout_predictions.npz"
    np.savez_compressed(
        npz,
        predictions=predictions,
        ground_truth=ground_truth,
        valid_labels=valid,
        errors=errors,
        keypoint_names=np.asarray(names),
        relative_images=np.asarray(keys),
    )
    prediction_csv = output_root / "dlc_camera_holdout_predictions.csv"
    _write_prediction_csv(output=prediction_csv, keys=keys, names=names, predictions=predictions)
    keypoint_csv = output_root / "dlc_camera_holdout_keypoint_metrics.csv"
    _write_keypoint_csv(keypoint_csv, metrics["per_keypoint"])
    error_figure = output_root / "dlc_camera_holdout_error_distribution.png"
    _write_error_figure(errors=errors, valid=valid, metrics=metrics, output=error_figure)
    montage = output_root / "dlc_camera_holdout_overlay_montage.jpg"
    montage_count = _write_overlay_montage(
        image_paths=image_paths,
        ground_truth=ground_truth,
        predictions=predictions,
        errors=errors,
        output=montage,
    )
    quality_passed = (
        True
        if maximum_mean_error_px is None
        else metrics["mean_error_px"] <= maximum_mean_error_px
    )
    summary = {
        "evaluation_completed": True,
        "quality_passed": quality_passed,
        "protocol": "external_camera_holdout",
        "metric_scope": "published_prediction_reference_regression_not_manual_ground_truth",
        "labels_source": (
            "published DLC prediction/reference table; original manually labeled project unavailable"
        ),
        "checkpoint_prefix": str(checkpoint_prefix.resolve()),
        "label_h5": str(label_h5.resolve()),
        "label_h5_sha256": _sha256(label_h5.resolve()),
        "source_project_root": str(source_project_root.resolve()),
        "maximum_mean_error_px": maximum_mean_error_px,
        "metrics": metrics,
        "runtime": runtime,
        "visualization_sample_count": montage_count,
        "outputs": {
            "predictions_npz": str(npz),
            "predictions_csv": str(prediction_csv),
            "keypoint_metrics_csv": str(keypoint_csv),
            "error_distribution_png": str(error_figure),
            "overlay_montage_jpg": str(montage),
        },
    }
    (output_root / "evaluation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary

