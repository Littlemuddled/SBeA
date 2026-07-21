"""独立验收从公开视频重建的DLC训练与相机留出数据。"""

from __future__ import annotations

import csv
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd


def _load_json(path: Path) -> dict[str, Any]:
    """读取非空JSON，并拒绝非映射根节点。"""

    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"缺少非空DLC审计输入: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"DLC审计JSON根节点不是映射: {path}")
    return value


def _decode_image(path: Path, expected_size: int | None = None) -> np.ndarray:
    """实际解码图片，不能用文件存在和尺寸代替内容检查。"""

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise RuntimeError(f"DLC图片无法解码: {path}")
    if expected_size is not None and image.shape[:2] != (expected_size, expected_size):
        raise RuntimeError(
            f"DLC crop尺寸错误: {path}: {image.shape[:2]} != "
            f"{(expected_size, expected_size)}"
        )
    return image


def _dashboard(left: Path, right: Path, output: Path) -> None:
    """并排保存公开crop与相机留出拼图，提供直接人工检查入口。"""

    images = [_decode_image(left), _decode_image(right)]
    width = 1280
    resized = []
    for image in images:
        scale = width / image.shape[1]
        resized.append(
            cv2.resize(
                image,
                (width, max(1, round(image.shape[0] * scale))),
                interpolation=cv2.INTER_AREA,
            )
        )
    height = max(image.shape[0] for image in resized)
    canvas = np.zeros((height, width * 2, 3), dtype=np.uint8)
    for index, image in enumerate(resized):
        canvas[: image.shape[0], index * width : (index + 1) * width] = image
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.stem + ".tmp.png")
    if not cv2.imwrite(str(temporary), canvas):
        raise RuntimeError(f"无法写DLC重建审计图: {temporary}")
    os.replace(temporary, output)
    decoded = _decode_image(output)
    if float(decoded.std()) <= 1.0:
        raise RuntimeError("DLC重建审计图接近空白")


def audit_rebuilt_dlc_dataset(
    *, source_project: Path, holdout_root: Path, output_root: Path
) -> dict[str, Any]:
    """逐图解码并核对split、HDF5、训练配置和可视化。"""

    source_project = source_project.resolve()
    holdout_root = holdout_root.resolve()
    output_root = output_root.resolve()
    public = _load_json(source_project / "published_pose_project_summary.json")
    holdout = _load_json(holdout_root / "camera_holdout_summary.json")
    if public.get("success") is not True or holdout.get("success") is not True:
        raise RuntimeError("DLC重建或相机留出摘要未声明成功")
    if public.get("training_dataset_created") is not True:
        raise RuntimeError("公开DLC重建没有创建训练数据集")
    if holdout.get("training_dataset_created") is not True:
        raise RuntimeError("DLC相机留出工程没有创建训练数据集")

    manifest_path = Path(str(holdout.get("manifest", ""))).resolve()
    if not manifest_path.is_file() or manifest_path.stat().st_size == 0:
        raise RuntimeError(f"缺少DLC相机留出manifest: {manifest_path}")
    rows = list(csv.DictReader(manifest_path.open(encoding="utf-8")))
    required_columns = {"split", "camera", "relative_image", "source_image"}
    if not rows or set(rows[0]) != required_columns:
        raise RuntimeError("DLC相机留出manifest列契约错误")
    paths = [Path(row["source_image"]).resolve() for row in rows]
    if len(paths) != len(set(paths)):
        raise RuntimeError("DLC相机留出manifest含重复图片路径")
    expected_total = int(holdout["training_image_count"]) + int(
        holdout["holdout_image_count"]
    )
    if len(rows) != expected_total or len(rows) != int(public["training_image_count"]):
        raise RuntimeError(
            f"DLC图片总数不一致: manifest={len(rows)} "
            f"holdout_summary={expected_total} public_summary={public.get('training_image_count')}"
        )

    split_counts = Counter(row["split"] for row in rows)
    camera_counts = Counter(row["camera"] for row in rows)
    if split_counts != Counter(
        train=int(holdout["training_image_count"]),
        holdout=int(holdout["holdout_image_count"]),
    ):
        raise RuntimeError(f"DLC split计数与摘要不一致: {split_counts}")
    expected_cameras = set(holdout["training_cameras"]) | {holdout["holdout_camera"]}
    if set(camera_counts) != expected_cameras:
        raise RuntimeError(f"DLC相机集合不一致: {sorted(camera_counts)}")

    minimum_std = float("inf")
    for index, path in enumerate(paths, start=1):
        image = _decode_image(path, expected_size=int(public["crop_size"]))
        minimum_std = min(minimum_std, float(image.std()))
        if index % 3000 == 0:
            print(f"dlc_rebuild_images_validated={index}/{len(paths)}", flush=True)
    if not np.isfinite(minimum_std) or minimum_std <= 1.0:
        raise RuntimeError(f"DLC重建crop存在近空白图片: minimum_std={minimum_std}")

    h5_rows = 0
    for record in holdout.get("camera_records", []):
        table = pd.read_hdf(Path(record["label_h5"]))
        if table.empty or len(table) != int(record["image_count"]):
            raise RuntimeError(f"DLC标签HDF5行数错误: {record}")
        h5_rows += len(table)
    if h5_rows != len(rows):
        raise RuntimeError(f"DLC HDF5总行数{h5_rows}与manifest {len(rows)}不一致")

    pose_configs = list(
        holdout_root.glob("dlc-models/iteration-*/*/train/pose_cfg.yaml")
    )
    if len(pose_configs) != 1 or not pose_configs[0].read_text(encoding="utf-8"):
        raise RuntimeError(f"DLC留出训练配置数量错误: {pose_configs}")
    public_montage = Path(str(public["visualization"])).resolve()
    holdout_montage = Path(str(holdout["visualization"])).resolve()
    dashboard = output_root / "dlc_rebuild_audit.png"
    _dashboard(public_montage, holdout_montage, dashboard)

    result = {
        "success": True,
        "source_project": str(source_project),
        "holdout_root": str(holdout_root),
        "manifest": str(manifest_path),
        "decoded_image_count": len(paths),
        "split_counts": dict(split_counts),
        "camera_counts": dict(camera_counts),
        "hdf5_row_count": h5_rows,
        "crop_size": int(public["crop_size"]),
        "minimum_image_std": minimum_std,
        "pose_config": str(pose_configs[0]),
        "dashboard": str(dashboard),
        "old_files_modified": False,
        "output_files": [str(dashboard)],
    }
    output_root.mkdir(parents=True, exist_ok=True)
    output = output_root / "dlc_rebuild_audit.json"
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, output)
    return result

