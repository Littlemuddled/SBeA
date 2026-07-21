"""为公开 DLC crop 建立按相机隔离的训练/外部验证协议。

原公开工程把四个相机的相邻视频帧随机切成训练集和测试集。这种划分适合检查代码能否
收敛，却不能可靠衡量模型对未见视角的泛化能力。本模块不复制上万张图片，而是在独立
工程中只链接训练相机目录，并把完整的留出相机保存在外部评价清单中。

注意：公开 CSV 来自作者发布的姿态预测/参考结果，并不是原始人工标注。因此这里的指标
必须称为“公开参考回归”，不能冒充论文人工测试集指标。
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import pandas as pd
import yaml


def _sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """流式计算文件哈希，避免把 HDF5/CSV 一次性读入内存。"""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _camera_name(video_path: str | Path) -> str:
    """从 DLC ``video_sets`` 的视频路径得到对应 ``labeled-data`` 目录名。"""

    return Path(str(video_path)).stem


def _read_label_table(label_h5: Path) -> pd.DataFrame:
    """读取并校验一台相机的 DLC 标签表。"""

    if not label_h5.is_file():
        raise FileNotFoundError(label_h5)
    table = pd.read_hdf(label_h5)
    if table.empty or table.columns.nlevels != 3:
        raise RuntimeError(f"Malformed DLC label table: {label_h5}")
    coordinates = set(map(str, table.columns.get_level_values(2)))
    if not {"x", "y"} <= coordinates:
        raise RuntimeError(f"DLC table lacks x/y coordinates: {label_h5}")
    return table


def _index_key(value: Any) -> str:
    """把 DLC 可能使用的字符串或 MultiIndex 路径统一成 POSIX 相对路径。"""

    if isinstance(value, tuple):
        return "/".join(str(part) for part in value)
    return str(value).replace("\\", "/")


def _write_split_montage(
    *,
    samples: list[tuple[Path, pd.Series, str]],
    output: Path,
) -> int:
    """绘制训练/留出样本和标签点，使数据划分可被人直接检查。"""

    tiles: list[np.ndarray] = []
    for image_path, row, label in samples:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Cannot decode DLC crop: {image_path}")
        scorer = row.index.get_level_values(0)[0]
        bodyparts = list(dict.fromkeys(map(str, row.index.get_level_values(1))))
        for bodypart in bodyparts:
            x = float(row[(scorer, bodypart, "x")])
            y = float(row[(scorer, bodypart, "y")])
            if np.isfinite([x, y]).all():
                cv2.circle(image, (round(x), round(y)), 3, (0, 255, 255), -1)
        cv2.rectangle(image, (0, 0), (image.shape[1], 30), (0, 0, 0), -1)
        color = (80, 230, 80) if label.startswith("train") else (80, 180, 255)
        cv2.putText(
            image,
            label,
            (6, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
            cv2.LINE_AA,
        )
        tiles.append(image)
    if not tiles:
        raise RuntimeError("No DLC split samples were selected for visualization")

    tile_width, tile_height, columns = 320, 350, 4
    normalized: list[np.ndarray] = []
    for image in tiles:
        scale = min(tile_width / image.shape[1], tile_height / image.shape[0])
        resized = cv2.resize(
            image,
            (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
        tile = np.zeros((tile_height, tile_width, 3), dtype=np.uint8)
        y0 = (tile_height - resized.shape[0]) // 2
        x0 = (tile_width - resized.shape[1]) // 2
        tile[y0 : y0 + resized.shape[0], x0 : x0 + resized.shape[1]] = resized
        normalized.append(tile)
    blank = np.zeros_like(normalized[0])
    rows = []
    for start in range(0, len(normalized), columns):
        row_tiles = normalized[start : start + columns]
        row_tiles += [blank] * (columns - len(row_tiles))
        rows.append(np.concatenate(row_tiles, axis=1))
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), np.concatenate(rows, axis=0)):
        raise RuntimeError(f"Cannot write DLC split montage: {output}")
    return len(tiles)


def _ensure_directory_link(link: Path, target: Path) -> None:
    """建立只读数据目录链接；遇到同名普通文件或错误目标时立即失败。"""

    target = target.resolve()
    if not target.is_dir():
        raise FileNotFoundError(target)
    if link.is_symlink():
        if link.resolve() != target:
            raise RuntimeError(f"Existing symlink points elsewhere: {link} -> {link.resolve()}")
        return
    if link.exists():
        raise FileExistsError(f"Refusing to replace existing path: {link}")
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target, target_is_directory=True)


def _select_camera_samples(
    *,
    project_root: Path,
    camera: str,
    table: pd.DataFrame,
    split: str,
) -> list[tuple[Path, pd.Series, str]]:
    """均匀抽取首、中、尾三张图用于划分可视化。"""

    positions = np.linspace(0, len(table) - 1, min(3, len(table)), dtype=int)
    samples = []
    # 公开目录名很长，直接写到320像素tile会被截断；保留可辨识的相机编号即可。
    short_camera = f"cam{camera.rsplit('camera-', 1)[-1]}" if "camera-" in camera else camera
    for position in positions:
        row = table.iloc[int(position)]
        key = _index_key(table.index[int(position)])
        samples.append((project_root / key, row, f"{split} {short_camera} #{position}"))
    return samples


def build_camera_holdout_project(
    *,
    source_config: Path,
    output_root: Path,
    training_cameras: Iterable[str],
    holdout_camera: str,
    training_fraction: float = 0.9,
    create_training_dataset: bool = False,
) -> dict[str, Any]:
    """建立相机级无泄漏工程，并返回可审计摘要。

    ``training_fraction`` 只控制训练相机内部用于选快照的随机子划分；完整留出相机从未
    出现在训练工程中，最终质量只由外部评价脚本计算。
    """

    source_config = source_config.resolve()
    output_root = output_root.resolve()
    if not source_config.is_file():
        raise FileNotFoundError(source_config)
    if not 0 < training_fraction < 1:
        raise ValueError("training_fraction must be between zero and one")
    requested_training = list(dict.fromkeys(map(str, training_cameras)))
    if not requested_training:
        raise ValueError("At least one training camera is required")
    if holdout_camera in requested_training:
        raise ValueError("Holdout camera cannot also be a training camera")

    source_payload = yaml.safe_load(source_config.read_text(encoding="utf-8"))
    if not isinstance(source_payload, dict):
        raise RuntimeError(f"Malformed DLC config: {source_config}")
    source_project = Path(source_payload.get("project_path", source_config.parent)).resolve()
    video_sets = source_payload.get("video_sets")
    if not isinstance(video_sets, dict) or not video_sets:
        raise RuntimeError("DLC source config has no video_sets mapping")
    videos_by_camera = {_camera_name(path): (str(path), settings) for path, settings in video_sets.items()}
    requested = requested_training + [holdout_camera]
    missing = [camera for camera in requested if camera not in videos_by_camera]
    if missing:
        raise RuntimeError(f"Requested cameras are absent from source config: {missing}")

    config_path = output_root / "config.yaml"
    output_root.mkdir(parents=True, exist_ok=True)
    label_root = output_root / "labeled-data"
    label_root.mkdir(exist_ok=True)

    manifest_rows: list[dict[str, Any]] = []
    camera_records: list[dict[str, Any]] = []
    montage_samples: list[tuple[Path, pd.Series, str]] = []
    train_keys: set[str] = set()
    holdout_keys: set[str] = set()
    scorer = str(source_payload.get("scorer", ""))
    if not scorer:
        raise RuntimeError("DLC source config has no scorer")

    for camera in requested:
        split = "train" if camera in requested_training else "holdout"
        source_dir = source_project / "labeled-data" / camera
        label_h5 = source_dir / f"CollectedData_{scorer}.h5"
        label_csv = source_dir / f"CollectedData_{scorer}.csv"
        if not label_csv.is_file():
            raise FileNotFoundError(label_csv)
        table = _read_label_table(label_h5)
        keys = [_index_key(index) for index in table.index]
        if len(keys) != len(set(keys)):
            raise RuntimeError(f"Duplicate image paths in {label_h5}")
        expected_prefix = f"labeled-data/{camera}/"
        if any(not key.startswith(expected_prefix) for key in keys):
            raise RuntimeError(f"Label index escapes camera directory {camera}")
        destination_set = train_keys if split == "train" else holdout_keys
        destination_set.update(keys)
        for key in keys:
            image_path = source_project / key
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            manifest_rows.append(
                {
                    "split": split,
                    "camera": camera,
                    "relative_image": key,
                    "source_image": str(image_path.resolve()),
                }
            )
        if split == "train":
            _ensure_directory_link(label_root / camera, source_dir)
        camera_records.append(
            {
                "camera": camera,
                "split": split,
                "image_count": len(table),
                "label_h5": str(label_h5),
                "label_h5_sha256": _sha256(label_h5),
                "label_csv": str(label_csv),
                "label_csv_sha256": _sha256(label_csv),
                "video": videos_by_camera[camera][0],
            }
        )
        montage_samples.extend(
            _select_camera_samples(
                project_root=source_project,
                camera=camera,
                table=table,
                split=split,
            )
        )

    overlap = train_keys & holdout_keys
    if overlap:
        raise RuntimeError(f"Train/holdout image leakage detected: {sorted(overlap)[:3]}")

    target_payload = dict(source_payload)
    target_payload["Task"] = f"{source_payload.get('Task', 'sbea_pose')}_camera_holdout"
    target_payload["project_path"] = str(output_root)
    target_payload["TrainingFraction"] = [float(training_fraction)]
    target_payload["numframes2pick"] = len(train_keys)
    target_payload["video_sets"] = {
        videos_by_camera[camera][0]: videos_by_camera[camera][1]
        for camera in requested_training
    }
    serialized_config = yaml.safe_dump(target_payload, sort_keys=False, allow_unicode=True)
    if config_path.exists():
        current = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if current != target_payload:
            raise RuntimeError(f"Existing holdout config differs; refusing overwrite: {config_path}")
    else:
        config_path.write_text(serialized_config, encoding="utf-8")

    manifest = output_root / "camera_holdout_manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)
    montage = output_root / "visualizations" / "camera_holdout_split_montage.jpg"
    montage_count = _write_split_montage(samples=montage_samples, output=montage)

    if create_training_dataset:
        # 延迟导入，纯协议检查和单元测试不初始化 TensorFlow/GPU。
        import deeplabcut

        deeplabcut.create_training_dataset(
            str(config_path),
            num_shuffles=1,
            userfeedback=False,
            net_type=str(target_payload.get("default_net_type", "resnet_50")),
            augmenter_type=str(target_payload.get("default_augmenter", "default")),
        )

    summary = {
        "success": True,
        "protocol": "camera_level_holdout",
        "metric_scope": "published_prediction_reference_regression_not_manual_ground_truth",
        "source_config": str(source_config),
        "source_config_sha256": _sha256(source_config),
        "config": str(config_path),
        "training_cameras": requested_training,
        "holdout_camera": holdout_camera,
        "training_fraction_within_training_cameras": training_fraction,
        "training_image_count": len(train_keys),
        "holdout_image_count": len(holdout_keys),
        "path_overlap_count": len(overlap),
        "camera_records": camera_records,
        "manifest": str(manifest),
        "manifest_sha256": _sha256(manifest),
        "visualization": str(montage),
        "visualization_sample_count": montage_count,
        "training_dataset_created": create_training_dataset,
        "labels_source": (
            "published DLC prediction/reference CSV; original manually labeled project unavailable"
        ),
    }
    (output_root / "camera_holdout_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
