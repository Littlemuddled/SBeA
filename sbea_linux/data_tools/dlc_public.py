"""把论文公开的双鼠、多视角 DLC CSV 构建成 Linux 可训练工程。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd


SBEA_SKELETON = [
    ["nose", "left_ear"],
    ["nose", "right_ear"],
    ["left_ear", "neck"],
    ["right_ear", "neck"],
    ["neck", "back"],
    ["back", "root_tail"],
    ["root_tail", "mid_tail"],
    ["mid_tail", "tip_tail"],
    ["neck", "left_front_limb"],
    ["neck", "right_front_limb"],
    ["back", "left_hind_limb"],
    ["back", "right_hind_limb"],
]


def read_published_pose_csv(path: Path) -> tuple[list[str], np.ndarray]:
    """读取 DLC 三层表头，返回 ``(关键点名, frame×keypoint×3)``。"""
    table = pd.read_csv(path, header=[0, 1, 2], index_col=0)
    if table.empty or table.columns.nlevels != 3:
        raise RuntimeError(f"Malformed DLC CSV: {path}")
    names = list(dict.fromkeys(map(str, table.columns.get_level_values(1))))
    points = np.full((len(table), len(names), 3), np.nan, dtype=np.float64)
    for keypoint_index, name in enumerate(names):
        for coordinate_index, coordinate in enumerate(("x", "y", "likelihood")):
            selected = table.loc[:, (slice(None), name, coordinate)]
            if selected.shape[1] != 1:
                raise RuntimeError(
                    f"Expected one scorer for {name}/{coordinate} in {path}"
                )
            points[:, keypoint_index, coordinate_index] = selected.iloc[:, 0].to_numpy(
                dtype=np.float64
            )
    if not np.isfinite(points).all():
        raise RuntimeError(f"Published pose CSV contains non-finite values: {path}")
    return names, points


def _crop_bounds(
    points_xy: np.ndarray,
    valid: np.ndarray,
    width: int,
    height: int,
    margin_fraction: float,
) -> tuple[int, int, int, int]:
    if valid.sum() < 2:
        raise RuntimeError("Fewer than two confident points cannot define a mouse crop")
    selected = points_xy[valid]
    minimum = selected.min(axis=0)
    maximum = selected.max(axis=0)
    margin = max(20.0, float(np.max(maximum - minimum)) * margin_fraction)
    x1 = max(0, int(np.floor(minimum[0] - margin)))
    y1 = max(0, int(np.floor(minimum[1] - margin)))
    x2 = min(width, int(np.ceil(maximum[0] + margin)) + 1)
    y2 = min(height, int(np.ceil(maximum[1] + margin)) + 1)
    if x2 - x1 < 2 or y2 - y1 < 2:
        raise RuntimeError(f"Degenerate published pose crop: {(x1, y1, x2, y2)}")
    return x1, y1, x2, y2


def _crop_validity(likelihood: np.ndarray, label_valid: np.ndarray) -> tuple[np.ndarray, bool]:
    """选择仅用于定位 crop 的点，并明确标记低置信回退。

    公开 CSV 有极少数帧所有关键点的 likelihood 都低于训练阈值。此时不能把
    低置信点写成标签，但也不应丢掉全量帧。我们只取 likelihood 最高的两个有限
    坐标确定 crop；训练标签仍完全遵循 ``label_valid`` 并写 NaN。
    """

    if int(label_valid.sum()) >= 2:
        return label_valid, False
    if len(likelihood) < 2 or not np.isfinite(likelihood).all():
        raise RuntimeError("Published pose likelihood cannot define a fallback crop")
    selected = np.argsort(likelihood, kind="stable")[-2:]
    crop_valid = np.zeros_like(label_valid, dtype=bool)
    crop_valid[selected] = True
    return crop_valid, True


def _checked_existing_image(path: Path, crop_size: int) -> bool:
    if not path.exists():
        return False
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (crop_size, crop_size):
        raise RuntimeError(f"Existing DLC crop is corrupt; refusing overwrite: {path}")
    return True


def _pose_overlay(image: np.ndarray, xy: np.ndarray, valid: np.ndarray, label: str) -> np.ndarray:
    output = image.copy()
    for point, is_valid in zip(xy, valid):
        if is_valid:
            cv2.circle(output, tuple(np.round(point).astype(int)), 3, (0, 255, 255), -1)
    cv2.rectangle(output, (0, 0), (output.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(
        output, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
        (255, 255, 255), 1, cv2.LINE_AA,
    )
    return output


def _write_montage(samples: list[np.ndarray], output: Path) -> None:
    columns = 4
    blank = np.zeros_like(samples[0])
    rows = []
    for start in range(0, len(samples), columns):
        row = samples[start : start + columns]
        row += [blank] * (columns - len(row))
        rows.append(np.concatenate(row, axis=1))
    montage = np.concatenate(rows, axis=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), montage):
        raise RuntimeError(f"Cannot write DLC label montage: {output}")


def build_public_dlc_project(
    *,
    source_root: Path,
    output_root: Path,
    project_name: str,
    scorer: str,
    crop_size: int,
    training_fraction: float,
    likelihood_threshold: float,
    margin_fraction: float,
    create_training_dataset: bool,
) -> dict[str, Any]:
    """使用 4 视角×2 鼠×全部帧构建标准 DLC 单动物 crop 工程。"""
    if crop_size < 32 or not 0 < training_fraction < 1:
        raise ValueError("Invalid crop size or training fraction")
    if not 0 <= likelihood_threshold <= 1 or margin_fraction <= 0:
        raise ValueError("Invalid likelihood threshold or crop margin")
    videos = sorted(source_root.glob("valid_seg-1-mouse-day1-camera-*.avi"))
    if len(videos) != 4:
        raise RuntimeError(f"Expected four public pose videos, found {videos}")

    import deeplabcut
    from deeplabcut.utils import auxiliaryfunctions

    output_root.mkdir(parents=True, exist_ok=True)
    existing = list(output_root.glob(f"{project_name}-{scorer}-*/config.yaml"))
    if len(existing) > 1:
        raise RuntimeError(f"Multiple existing DLC projects: {existing}")
    if existing:
        config_path = existing[0]
        resumed_project = True
    else:
        config_path = Path(
            deeplabcut.create_new_project(
                project_name,
                scorer,
                [str(path.resolve()) for path in videos],
                working_directory=str(output_root.resolve()),
                copy_videos=False,
            )
        )
        resumed_project = False
    project_root = config_path.parent
    expected_names: list[str] | None = None
    total_images = written_images = resumed_images = low_likelihood_points = 0
    fallback_crop_count = zero_confident_label_image_count = 0
    camera_summaries = []
    montage_samples: list[np.ndarray] = []
    for camera_index, video in enumerate(videos, 1):
        pose_by_mouse = []
        for mouse_index in (1, 2):
            csv_path = source_root / f"single_{mouse_index}_{video.stem}.csv"
            if not csv_path.is_file():
                raise RuntimeError(f"Missing public pose CSV: {csv_path}")
            names, points = read_published_pose_csv(csv_path)
            if expected_names is None:
                expected_names = names
            elif names != expected_names:
                raise RuntimeError(f"Keypoint names differ in {csv_path}")
            pose_by_mouse.append((csv_path, points))
        frame_count = min(len(value[1]) for value in pose_by_mouse)
        capture = cv2.VideoCapture(str(video))
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open public pose video: {video}")
        video_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if video_count != frame_count:
            raise RuntimeError(
                f"Video/CSV frame mismatch for {video}: {video_count} != {frame_count}"
            )
        label_root = project_root / "labeled-data" / video.stem
        label_root.mkdir(parents=True, exist_ok=True)
        rows: list[np.ndarray] = []
        indices: list[str] = []
        sample_frames = {0, frame_count // 2, frame_count - 1}
        for frame_index in range(frame_count):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Cannot read {video} frame {frame_index}")
            height, width = frame.shape[:2]
            for mouse_index, (_, points) in enumerate(pose_by_mouse, 1):
                source = points[frame_index]
                valid = source[:, 2] >= likelihood_threshold
                low_likelihood_points += int((~valid).sum())
                if not np.any(valid):
                    zero_confident_label_image_count += 1
                crop_valid, used_fallback = _crop_validity(source[:, 2], valid)
                fallback_crop_count += int(used_fallback)
                x1, y1, x2, y2 = _crop_bounds(
                    source[:, :2], crop_valid, width, height, margin_fraction
                )
                image_name = f"img{frame_index:06d}_mouse{mouse_index}.png"
                image_path = label_root / image_name
                crop = cv2.resize(
                    frame[y1:y2, x1:x2],
                    (crop_size, crop_size),
                    interpolation=cv2.INTER_LINEAR,
                )
                if _checked_existing_image(image_path, crop_size):
                    resumed_images += 1
                else:
                    temporary = image_path.with_name(image_path.stem + ".part.png")
                    if not cv2.imwrite(str(temporary), crop):
                        raise RuntimeError(f"Cannot write DLC crop: {temporary}")
                    temporary.replace(image_path)
                    written_images += 1
                xy = source[:, :2].copy()
                xy[:, 0] = (xy[:, 0] - x1) / (x2 - x1) * crop_size
                xy[:, 1] = (xy[:, 1] - y1) / (y2 - y1) * crop_size
                xy[~valid] = np.nan
                rows.append(xy.reshape(-1))
                indices.append(f"labeled-data/{video.stem}/{image_name}")
                total_images += 1
                if frame_index in sample_frames:
                    montage_samples.append(
                        _pose_overlay(
                            crop,
                            xy,
                            valid,
                            f"cam{camera_index} mouse{mouse_index} frame{frame_index}",
                        )
                    )
            if (frame_index + 1) % 100 == 0:
                print(
                    f"camera={camera_index} frames={frame_index + 1}/{frame_count}",
                    flush=True,
                )
        capture.release()
        columns = pd.MultiIndex.from_product(
            [[scorer], expected_names, ["x", "y"]],
            names=["scorer", "bodyparts", "coords"],
        )
        table = pd.DataFrame(rows, index=indices, columns=columns)
        table.to_hdf(label_root / f"CollectedData_{scorer}.h5", key="df_with_missing", mode="w")
        table.to_csv(label_root / f"CollectedData_{scorer}.csv")
        camera_summaries.append(
            {"video": str(video), "frame_count": frame_count, "image_count": len(rows)}
        )

    assert expected_names is not None
    valid_skeleton = [edge for edge in SBEA_SKELETON if set(edge) <= set(expected_names)]
    config = auxiliaryfunctions.read_config(str(config_path))
    config["bodyparts"] = expected_names
    config["skeleton"] = valid_skeleton
    config["TrainingFraction"] = [training_fraction]
    config["default_net_type"] = "resnet_50"
    config["default_augmenter"] = "default"
    config["batch_size"] = 1
    config["numframes2pick"] = total_images
    auxiliaryfunctions.write_config(str(config_path), config)
    if create_training_dataset:
        deeplabcut.create_training_dataset(
            str(config_path),
            num_shuffles=1,
            userfeedback=False,
            net_type="resnet_50",
            augmenter_type="default",
        )
    montage = project_root / "visualizations" / "published_pose_label_montage.jpg"
    _write_montage(montage_samples, montage)
    summary = {
        "success": True,
        "config": str(config_path),
        "source_root": str(source_root),
        "resumed_project": resumed_project,
        "training_image_count": total_images,
        "written_image_count": written_images,
        "resumed_image_count": resumed_images,
        "camera_count": len(videos),
        "mouse_track_count": 2,
        "keypoint_count": len(expected_names),
        "keypoint_names": expected_names,
        "crop_size": crop_size,
        "likelihood_threshold": likelihood_threshold,
        "low_likelihood_point_count": low_likelihood_points,
        "fallback_crop_count": fallback_crop_count,
        "zero_confident_label_image_count": zero_confident_label_image_count,
        "fallback_crop_policy": (
            "when fewer than two points meet the label threshold, use the two highest "
            "likelihood coordinates for crop location only; labels remain NaN"
        ),
        "labels_source": (
            "published DLC prediction/reference CSV; the original manually labeled "
            "DLC project was not released"
        ),
        "training_dataset_created": create_training_dataset,
        "cameras": camera_summaries,
        "visualization": str(montage),
    }
    (project_root / "published_pose_project_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
