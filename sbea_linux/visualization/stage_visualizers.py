"""按流水线阶段生成 PNG/MP4，并统一写可视化清单。

数值结果和可视化结果采用“先数据、后渲染”的两步契约。任何渲染错误都会让
当前阶段失败，不会写一个空图后继续，也不会修改前序模型输出。
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from matplotlib import pyplot as plt

from sbea_linux.config import PipelineConfig

from .common import (
    assert_visual_files,
    atomic_json,
    bgr_color,
    contact_sheet,
    finish_video_writer,
    normalize_points_to_canvas,
    open_video_writer,
    rgb_color,
    save_figure,
)


INFERENCE_STAGES = {
    "preflight",
    "sync_check",
    "segmentation",
    "pose2d",
    "reconstruction",
    "identity",
    "quality_report",
    "social_features",
    "behavior_l1",
    "behavior_l2_init",
    "behavior_l2_aca",
    "behavior_map",
    "behavior_consensus",
}

TRAINING_STAGE_DIRS = {
    "yolact_pseudo": "yolact_pseudo",
    "yolact_dataset": "yolact_dataset",
    "yolact_train": "yolact_model",
    "coca_dataset": "coca_dataset",
    "vistr_train": "vistr_model",
    "reid_dataset": "reid_dataset",
    "reid_manifest": "reid_manifest",
    "reid_train": "reid_model",
    "dlc_dataset": "dlc_project",
    "dlc_train": "dlc_model",
}


def _settings(config: PipelineConfig) -> dict[str, Any]:
    raw = config.raw.get("visualization", {})
    return {
        "enabled": bool(raw.get("enabled", True)),
        "required": bool(raw.get("required", True)),
        "max_video_frames": int(raw.get("max_video_frames", 300)),
        "video_fps": float(raw.get("video_fps", min(config.raw["dataset"]["fps"], 30.0))),
        "sample_count": int(raw.get("sample_count", 12)),
        "draw_low_confidence": bool(raw.get("draw_low_confidence", False)),
    }


def _stage_root(config: PipelineConfig, stage: str) -> Path:
    if stage in INFERENCE_STAGES:
        return config.output_dir / "stages" / stage
    if stage in TRAINING_STAGE_DIRS:
        return config.output_dir / "training" / TRAINING_STAGE_DIRS[stage]
    raise ValueError(f"未知可视化阶段: {stage}")


def _write_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp" + path.suffix)
    if not cv2.imwrite(str(temporary), image):
        raise RuntimeError(f"OpenCV 无法写入图片: {temporary}")
    if temporary.stat().st_size == 0:
        raise RuntimeError(f"OpenCV 写出了空图片: {temporary}")
    temporary.replace(path)


def _summary_card(stage_root: Path, visual_root: Path, stage: str) -> Path:
    """生成一张阶段摘要卡；它也是训练阶段没有逐帧视频时的最低可读产物。"""

    candidates = sorted(stage_root.glob("*summary*.json"))
    candidates += [p for p in sorted(stage_root.glob("*.json")) if p not in candidates]
    payload: dict[str, Any] = {}
    source = None
    for candidate in candidates:
        if candidate.name in {"status.json", "visualization_manifest.json"}:
            continue
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
            source = candidate
            break
        except (OSError, json.JSONDecodeError):
            continue
    if not payload:
        status = stage_root / "status.json"
        if status.is_file():
            payload = json.loads(status.read_text(encoding="utf-8"))
            source = status
    if not payload:
        payload = {"stage": stage, "directory": str(stage_root)}

    rows = []
    for key, value in payload.items():
        if isinstance(value, (dict, list)):
            text = json.dumps(value, ensure_ascii=False)
            if len(text) > 100:
                text = text[:97] + "..."
        else:
            text = str(value)
        rows.append((str(key), text))
        if len(rows) >= 18:
            break
    figure, axis = plt.subplots(figsize=(12, max(4.5, 0.38 * len(rows) + 2.0)))
    axis.axis("off")
    axis.set_title(f"SBeA stage: {stage}", fontsize=17, loc="left")
    axis.text(
        0.0,
        0.94,
        f"source: {source if source else stage_root}",
        transform=axis.transAxes,
        fontsize=9,
        color="#555555",
    )
    table = axis.table(
        cellText=rows,
        colLabels=["field", "value"],
        cellLoc="left",
        colLoc="left",
        loc="center",
        colWidths=[0.26, 0.72],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.35)
    target = visual_root / "stage_summary.png"
    save_figure(figure, target)
    return target


def _read_video_frame(path: Path, frame_index: int) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"无法打开视频: {path}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"无法读取视频帧 {frame_index}: {path}")
    return frame


def _visualize_preflight(
    config: PipelineConfig, stage_root: Path, visual_root: Path, settings: dict[str, Any]
) -> list[Path]:
    images, labels = [], []
    base_start = int(config.raw["dataset"].get("frame_start", 0))
    for camera in config.cameras:
        frame_index = base_start + int(camera.get("sync_offset_frames", 0))
        images.append(_read_video_frame(Path(camera["video"]), frame_index))
        labels.append(f"{camera['name']} | source frame {frame_index}")
    output = visual_root / "camera_preview_montage.png"
    _write_png(output, contact_sheet(images, labels))
    return [output]


def _visualize_sync(
    config: PipelineConfig, stage_root: Path, visual_root: Path, settings: dict[str, Any]
) -> list[Path]:
    source = np.load(stage_root / "sync_diagnostics.npz")
    signals = np.asarray(source["normalized_motion_signals"])
    correlations = np.asarray(source["correlations"])
    lags = np.asarray(source["lags"])
    names = [str(value) for value in source["camera_names"]]
    figure, axes = plt.subplots(2, 1, figsize=(13, 8), constrained_layout=True)
    for index, name in enumerate(names):
        axes[0].plot(signals[index], label=name, linewidth=1)
        axes[1].plot(lags, correlations[index], label=name, linewidth=1.5)
    axes[0].set(title="Normalized inter-frame motion", xlabel="sample", ylabel="z-score")
    axes[1].set(title="Lag correlation", xlabel="lag (frames)", ylabel="correlation")
    axes[0].legend(ncol=min(4, len(names)))
    axes[1].legend(ncol=min(4, len(names)))
    axes[0].grid(alpha=0.2)
    axes[1].grid(alpha=0.2)
    output = visual_root / "synchronization_diagnostics.png"
    save_figure(figure, output)
    return [output]


def _segmentation_root(config: PipelineConfig) -> Path:
    value = config.raw.get("inputs", {}).get("segmentation_root")
    return Path(value) if value else config.output_dir / "stages" / "segmentation"


def _pose_root(config: PipelineConfig) -> Path:
    value = config.raw.get("inputs", {}).get("pose_root")
    return Path(value) if value else config.output_dir / "stages" / "pose2d"


def _decode_rle(rle: dict[str, Any]) -> np.ndarray:
    # 延迟导入，未运行分割阶段时不强迫其他可视化依赖 pycocotools。
    from pycocotools import mask as mask_util

    return mask_util.decode(rle).astype(bool)


def _visualize_segmentation(
    config: PipelineConfig, stage_root: Path, visual_root: Path, settings: dict[str, Any]
) -> list[Path]:
    outputs = []
    source_root = _segmentation_root(config)
    maximum = settings["max_video_frames"]
    target_fps = settings["video_fps"]
    for camera in config.cameras:
        stem = Path(camera["video"]).stem
        result_path = source_root / camera["name"] / f"{stem}-correctedresult.json"
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        segmentations = payload["annotations"][0]["segmentations"]
        count = min(len(segmentations), maximum)
        source_start = int(payload.get("source_frame_start", 0))
        capture = cv2.VideoCapture(str(camera["video"]))
        if not capture.isOpened():
            raise RuntimeError(f"无法打开分割源视频: {camera['video']}")
        capture.set(cv2.CAP_PROP_POS_FRAMES, source_start)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        target = visual_root / f"{camera['name']}_segmentation_overlay.mp4"
        writer, temporary = open_video_writer(target, target_fps, (width, height))
        for local_frame in range(count):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"分割可视化读取失败: {camera['name']} frame {local_frame}")
            overlay = frame.copy()
            for instance, rle in enumerate(segmentations[local_frame]):
                mask = _decode_rle(rle)
                color = np.asarray(bgr_color(instance), dtype=np.float32)
                overlay[mask] = (0.55 * overlay[mask] + 0.45 * color).astype(np.uint8)
                contours, _ = cv2.findContours(
                    mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                cv2.drawContours(overlay, contours, -1, bgr_color(instance), 2)
                ys, xs = np.nonzero(mask)
                if xs.size:
                    cv2.putText(
                        overlay,
                        f"track {instance}",
                        (int(xs.mean()), int(ys.mean())),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        bgr_color(instance),
                        2,
                        cv2.LINE_AA,
                    )
            cv2.putText(
                overlay,
                f"{camera['name']} | frame {source_start + local_frame}",
                (18, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            writer.write(overlay)
        capture.release()
        finish_video_writer(writer, temporary, target)
        outputs.append(target)
    return outputs


def _skeleton_indices(config: PipelineConfig) -> list[tuple[int, int]]:
    name_to_index = {name: index for index, name in enumerate(config.keypoints)}
    return [(name_to_index[a], name_to_index[b]) for a, b in config.raw["pose"]["skeleton"]]


def _visualize_pose2d(
    config: PipelineConfig, stage_root: Path, visual_root: Path, settings: dict[str, Any]
) -> list[Path]:
    outputs = []
    source_root = _pose_root(config)
    edges = _skeleton_indices(config)
    threshold = float(config.raw["pose"]["score_threshold"])
    base_start = int(config.raw["dataset"].get("frame_start", 0))
    for camera in config.cameras:
        data = np.load(source_root / camera["name"] / "dlc_video_poses.npz")
        points = np.asarray(data["keypoints"], dtype=np.float64)
        count = min(points.shape[0], settings["max_video_frames"])
        source_start = base_start + int(camera.get("sync_offset_frames", 0))
        capture = cv2.VideoCapture(str(camera["video"]))
        if not capture.isOpened():
            raise RuntimeError(f"无法打开姿态源视频: {camera['video']}")
        capture.set(cv2.CAP_PROP_POS_FRAMES, source_start)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        target = visual_root / f"{camera['name']}_pose_overlay.mp4"
        writer, temporary = open_video_writer(
            target, settings["video_fps"], (width, height)
        )
        for frame_index in range(count):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"姿态可视化读取失败: {camera['name']} frame {frame_index}")
            for animal in range(points.shape[1]):
                color = bgr_color(animal)
                xy = points[frame_index, animal, :, :2]
                score = points[frame_index, animal, :, 2]
                visible = np.isfinite(xy).all(axis=1) & (
                    (score >= threshold) | settings["draw_low_confidence"]
                )
                for first, second in edges:
                    if visible[first] and visible[second]:
                        cv2.line(frame, tuple(np.rint(xy[first]).astype(int)),
                                 tuple(np.rint(xy[second]).astype(int)), color, 2, cv2.LINE_AA)
                for keypoint in np.flatnonzero(visible):
                    cv2.circle(frame, tuple(np.rint(xy[keypoint]).astype(int)), 3, color, -1)
            cv2.putText(frame, f"{camera['name']} | pose frame {source_start + frame_index}",
                        (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (255, 255, 255), 2, cv2.LINE_AA)
            writer.write(frame)
        capture.release()
        finish_video_writer(writer, temporary, target)
        outputs.append(target)
    return outputs


def _find_reconstruction_npz(config: PipelineConfig, stage_root: Path) -> Path:
    files = sorted(stage_root.glob("*-reconstruction.npz"))
    if len(files) != 1:
        raise RuntimeError(f"重建阶段应恰有一个 reconstruction.npz，实际为 {len(files)}")
    return files[0]


def _draw_top_view_video(
    coords: np.ndarray,
    edges: list[tuple[int, int]],
    animal_names: list[str],
    target: Path,
    fps: float,
    maximum: int,
    title: str,
) -> Path:
    count = min(coords.shape[0], maximum)
    width, height = 960, 720
    mapped, limits = normalize_points_to_canvas(coords[:count, :, :, :2], width, height)
    writer, temporary = open_video_writer(target, fps, (width, height))
    for frame_index in range(count):
        canvas = np.full((height, width, 3), 250, np.uint8)
        cv2.putText(canvas, f"{title} | frame {frame_index}", (24, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (25, 25, 25), 2, cv2.LINE_AA)
        for animal in range(coords.shape[1]):
            color = bgr_color(animal)
            points = mapped[frame_index, animal]
            finite = np.isfinite(points).all(axis=1)
            for first, second in edges:
                if finite[first] and finite[second]:
                    cv2.line(canvas, tuple(np.rint(points[first]).astype(int)),
                             tuple(np.rint(points[second]).astype(int)), color, 2, cv2.LINE_AA)
            for keypoint in np.flatnonzero(finite):
                cv2.circle(canvas, tuple(np.rint(points[keypoint]).astype(int)), 4, color, -1)
            center = np.nanmean(points, axis=0)
            if np.isfinite(center).all():
                cv2.putText(canvas, animal_names[animal],
                            tuple(np.rint(center).astype(int)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, color, 2, cv2.LINE_AA)
        x0, x1, y0, y1 = limits
        cv2.putText(canvas, f"X [{x0:.1f}, {x1:.1f}]  Y [{y0:.1f}, {y1:.1f}]",
                    (24, height - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (60, 60, 60), 1, cv2.LINE_AA)
        writer.write(canvas)
    finish_video_writer(writer, temporary, target)
    return target


def _trajectory_figure(coords: np.ndarray, names: list[str], target: Path, title: str) -> Path:
    centers = np.nanmean(coords, axis=2)
    displacements = np.linalg.norm(np.diff(centers, axis=0), axis=-1)
    figure, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    for animal, name in enumerate(names):
        axes[0].plot(centers[:, animal, 0], centers[:, animal, 1],
                     color=rgb_color(animal), label=name, linewidth=1)
        axes[1].plot(displacements[:, animal], color=rgb_color(animal),
                     label=name, linewidth=1)
        # 把每只动物最大的三个跳跃直接标在图上，避免长录像中的细小异常被坐标轴淹没。
        finite = np.flatnonzero(np.isfinite(displacements[:, animal]))
        if finite.size:
            top = finite[np.argsort(displacements[finite, animal])[-3:]]
            axes[1].scatter(top + 1, displacements[top, animal], color=rgb_color(animal),
                            edgecolor="black", linewidth=0.5, s=35, zorder=3)
            for frame_index in top:
                axes[1].annotate(
                    f"f{frame_index + 1}",
                    (frame_index + 1, displacements[frame_index, animal]),
                    xytext=(4, 4),
                    textcoords="offset points",
                    fontsize=7,
                )
    axes[0].set(title=f"{title}: top-view trajectory", xlabel="x", ylabel="y")
    axes[0].axis("equal")
    axes[1].set(title="3D center displacement per frame", xlabel="frame", ylabel="distance")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend()
    save_figure(figure, target)
    return target


def _visualize_reconstruction(
    config: PipelineConfig, stage_root: Path, visual_root: Path, settings: dict[str, Any]
) -> list[Path]:
    data = np.load(_find_reconstruction_npz(config, stage_root), allow_pickle=True)
    coords = np.asarray(data["rotated_coords3d"], dtype=np.float64)
    names = [str(value) for value in config.raw["dataset"]["animal_ids"]]
    video = _draw_top_view_video(coords, _skeleton_indices(config), names,
                                 visual_root / "reconstruction_3d_top_view.mp4",
                                 settings["video_fps"], settings["max_video_frames"],
                                 "3D reconstruction")
    figure = _trajectory_figure(coords, names, visual_root / "reconstruction_trajectory.png",
                                "3D reconstruction")
    return [video, figure]


def _visualize_identity(
    config: PipelineConfig, stage_root: Path, visual_root: Path, settings: dict[str, Any]
) -> list[Path]:
    data = np.load(stage_root / "identity_predictions.npz", allow_pickle=True)
    coords = np.asarray(data["identity_coords3d"], dtype=np.float64)
    corrected = np.asarray(data["corrected_ids"]).astype(str)
    scores = np.asarray(data["assignment_scores"], dtype=np.float64)
    names = [str(value) for value in config.raw["dataset"]["animal_ids"]]
    video = _draw_top_view_video(coords, _skeleton_indices(config), names,
                                 visual_root / "identity_3d_top_view.mp4",
                                 settings["video_fps"], settings["max_video_frames"],
                                 "Identity-corrected 3D")
    figure, axes = plt.subplots(2, 1, figsize=(14, 6), constrained_layout=True)
    axes[0].plot(scores, color="#2457a7", linewidth=1)
    axes[0].set(title="Per-frame identity assignment score", ylabel="score")
    name_to_index = {name: index for index, name in enumerate(names)}
    timeline = np.vectorize(lambda value: name_to_index.get(value, -1))(corrected).T
    axes[1].imshow(timeline, aspect="auto", interpolation="nearest", cmap="tab20")
    axes[1].set(title="Corrected identity assigned to each track column",
                xlabel="frame", ylabel="track column",
                yticks=np.arange(corrected.shape[1]))
    output = visual_root / "identity_timeline.png"
    save_figure(figure, output)
    return [video, output]


def _visualize_quality(
    config: PipelineConfig, stage_root: Path, visual_root: Path, settings: dict[str, Any]
) -> list[Path]:
    # 质量阶段本身已经产生多张诊断图；这里生成统一缩略图，打开一张即可总览。
    images, labels = [], []
    for source in sorted(stage_root.glob("*.png")):
        image = cv2.imread(str(source))
        if image is not None:
            images.append(image)
            labels.append(source.name)
    if not images:
        raise RuntimeError("quality_report 没有可汇总的诊断图片")
    output = visual_root / "quality_dashboard.png"
    _write_png(output, contact_sheet(images[:6], labels[:6]))
    return [output]


def _visualize_social(
    config: PipelineConfig, stage_root: Path, visual_root: Path, settings: dict[str, Any]
) -> list[Path]:
    data = np.load(stage_root / "social_features.npz")
    speed = np.asarray(data["speed"], dtype=np.float64)
    distance = np.asarray(data["dist_body"], dtype=np.float64)
    movement = np.asarray(data["selseg"], dtype=np.float64)
    figure, axes = plt.subplots(3, 1, figsize=(14, 9), constrained_layout=True)
    for animal in range(speed.shape[1]):
        axes[0].plot(np.nanmean(speed[:, animal], axis=1), label=f"animal {animal}",
                     color=rgb_color(animal), linewidth=1)
    axes[0].set(title="Mean keypoint speed", ylabel="speed")
    axes[0].legend()
    axes[1].imshow(distance.T, aspect="auto", interpolation="nearest", cmap="viridis")
    axes[1].set(title="Inter-animal body distance features", ylabel="feature")
    axes[2].imshow(movement.T, aspect="auto", interpolation="nearest", cmap="coolwarm")
    axes[2].set(title="Selected centered social-pose features", xlabel="frame", ylabel="feature")
    output = visual_root / "social_feature_diagnostics.png"
    save_figure(figure, output)
    return [output]


def _visualize_l1(
    config: PipelineConfig, stage_root: Path, visual_root: Path, settings: dict[str, Any]
) -> list[Path]:
    modalities = ("movement", "speed", "distance")
    figure, axes = plt.subplots(2, 3, figsize=(17, 9), constrained_layout=True)
    for column, modality in enumerate(modalities):
        data = np.load(stage_root / f"l1_{modality}.npz")
        embedding = np.asarray(data["embedding"])
        labels = np.asarray(data["labels"])
        axes[0, column].scatter(embedding[:, 0], embedding[:, 1], c=labels,
                                s=3, cmap="turbo", rasterized=True)
        axes[0, column].set_title(f"{modality}: UMAP / L1 label")
        axes[1, column].imshow(labels[None, :], aspect="auto", interpolation="nearest", cmap="turbo")
        axes[1, column].set(title=f"{modality}: frame label timeline", xlabel="frame", yticks=[])
    output = visual_root / "l1_embeddings_and_timelines.png"
    save_figure(figure, output)
    return [output]


def _visualize_l2_init(
    config: PipelineConfig, stage_root: Path, visual_root: Path, settings: dict[str, Any]
) -> list[Path]:
    modalities = ("movement", "speed", "distance")
    figure, axes = plt.subplots(2, 3, figsize=(17, 10), constrained_layout=True)
    for column, modality in enumerate(modalities):
        data = np.load(stage_root / f"l2_initial_{modality}.npz")
        embedding = np.asarray(data["reduced_embedding"])
        similarity = np.asarray(data["propagated_similarity"])
        starts = np.asarray(data["starts"], dtype=int)
        segment_labels = np.asarray(data["segment_labels"], dtype=int)
        frame_labels = np.empty(embedding.shape[0], dtype=int)
        for index, (start, stop) in enumerate(zip(starts[:-1], starts[1:])):
            frame_labels[start:stop] = segment_labels[index]
        axes[0, column].scatter(embedding[:, 0], embedding[:, 1], c=frame_labels,
                                s=5, cmap="turbo", rasterized=True)
        axes[0, column].set_title(f"{modality}: propagated initialization")
        axes[1, column].imshow(similarity, aspect="auto", interpolation="nearest", cmap="magma")
        axes[1, column].set_title(f"{modality}: propagated similarity")
    output = visual_root / "l2_initialization_diagnostics.png"
    save_figure(figure, output)
    return [output]


def _visualize_l2_aca(
    config: PipelineConfig, stage_root: Path, visual_root: Path, settings: dict[str, Any]
) -> list[Path]:
    modalities = ("movement", "speed", "distance")
    figure, axes = plt.subplots(2, 3, figsize=(17, 8), constrained_layout=True)
    for column, modality in enumerate(modalities):
        data = np.load(stage_root / f"l2_{modality}.npz")
        boundaries = np.asarray(data["raw_frame_boundaries"], dtype=int)
        labels = np.asarray(data["segment_labels"], dtype=int)
        objectives = np.asarray(data["objectives"], dtype=float)
        frame_labels = np.full(int(boundaries[-1]), -1, dtype=int)
        for index, (start, stop) in enumerate(zip(boundaries[:-1], boundaries[1:])):
            frame_labels[start:stop] = labels[index]
        axes[0, column].imshow(frame_labels[None, :], aspect="auto",
                               interpolation="nearest", cmap="turbo")
        axes[0, column].set(title=f"{modality}: final ACA segmentation",
                            xlabel="frame", yticks=[])
        axes[1, column].plot(np.arange(1, objectives.size + 1), objectives, marker="o")
        axes[1, column].set(title=f"{modality}: ACA objective",
                            xlabel="iteration", ylabel="objective")
        axes[1, column].grid(alpha=0.2)
    output = visual_root / "l2_aca_segmentation_and_objectives.png"
    save_figure(figure, output)
    return [output]


def _visualize_behavior_map(
    config: PipelineConfig, stage_root: Path, visual_root: Path, settings: dict[str, Any]
) -> list[Path]:
    images, labels = [], []
    for name in ("behavior_atlas.png", "behavior_graph.png"):
        source = stage_root / name
        image = cv2.imread(str(source))
        if image is None:
            raise RuntimeError(f"行为图谱图片无法读取: {source}")
        images.append(image)
        labels.append(name)
    output = visual_root / "behavior_atlas_dashboard.png"
    _write_png(output, contact_sheet(images, labels, cell_width=620))
    return [output]


def _visualize_behavior_consensus(
    config: PipelineConfig, stage_root: Path, visual_root: Path, settings: dict[str, Any]
) -> list[Path]:
    """把共识时间线/共指派热图和最终有向图合成一张可读总览。"""

    images, labels = [], []
    for name in ("behavior_consensus_overview.png", "behavior_consensus_graph.png"):
        source = stage_root / name
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise RuntimeError(f"共识行为图无法读取: {source}")
        images.append(image)
        labels.append(name)
    output = visual_root / "behavior_consensus_dashboard.png"
    _write_png(output, contact_sheet(images, labels, cell_width=700))
    return [output]


def _find_dataset_images(stage_root: Path) -> list[Path]:
    extensions = {".jpg", ".jpeg", ".png"}
    return sorted(
        path for path in stage_root.rglob("*")
        if path.is_file() and path.suffix.lower() in extensions
        and "visualizations" not in path.parts
    )


def _visualize_training_generic(
    config: PipelineConfig, stage_root: Path, visual_root: Path, settings: dict[str, Any]
) -> list[Path]:
    """训练数据阶段做样本拼图；模型阶段至少做结构化摘要卡。"""

    images = _find_dataset_images(stage_root)
    if not images:
        return []
    count = min(settings["sample_count"], len(images))
    indices = np.linspace(0, len(images) - 1, count, dtype=int)
    selected = [images[index] for index in indices]
    decoded = [cv2.imread(str(path)) for path in selected]
    if any(image is None for image in decoded):
        raise RuntimeError("训练样本拼图包含无法解码的图片")
    output = visual_root / "training_samples_montage.png"
    _write_png(output, contact_sheet(decoded, [path.name for path in selected]))
    return [output]


def _visualize_reid_manifest(
    config: PipelineConfig, stage_root: Path, visual_root: Path, settings: dict[str, Any]
) -> list[Path]:
    """从固定 manifest 抽取跨 split/身份样本，验证路径和类别不是只存在于CSV。"""

    manifest_path = stage_root / "manifest.csv"
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"ReID manifest 没有样本: {manifest_path}")
    # 按 split、label 稳定排序后等距抽样，避免拼图只展示一个身份。
    rows.sort(key=lambda row: (row["split"], row["label"], row["path"]))
    count = min(settings["sample_count"], len(rows))
    indices = np.linspace(0, len(rows) - 1, count, dtype=int)
    selected = [rows[index] for index in indices]
    images = [cv2.imread(row["path"]) for row in selected]
    if any(image is None for image in images):
        raise RuntimeError("ReID manifest 拼图包含无法解码的源图片")
    labels = [f"{row['split']} | {row['label']} | {Path(row['path']).name}" for row in selected]
    output = visual_root / "reid_manifest_samples.png"
    _write_png(output, contact_sheet(images, labels))
    return [output]


def _numeric_history_from_summary(stage_root: Path) -> list[dict[str, float]]:
    summary_path = stage_root / "training_summary.json"
    if not summary_path.is_file():
        return []
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    history = summary.get("history", [])
    if not isinstance(history, list):
        return []
    return [row for row in history if isinstance(row, dict)]


def _numeric_history_from_csv(path: Path) -> list[dict[str, float]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    result = []
    for row in rows:
        parsed = {}
        for key, value in row.items():
            try:
                parsed[str(key)] = float(value)
            except (TypeError, ValueError):
                continue
        if parsed:
            result.append(parsed)
    return result


def _visualize_training_curve(
    config: PipelineConfig,
    stage_root: Path,
    visual_root: Path,
    settings: dict[str, Any],
) -> list[Path]:
    """绘制YOLACT/VisTR/ReID/DLC的真实训练损失和验证指标。

    smoke训练可能只有一个迭代/epoch，此时仍画真实数据点，并在标题中明确样本数，
    不用插值伪造一条平滑曲线。
    """

    history = _numeric_history_from_summary(stage_root)
    history_csv = stage_root / "history.csv"
    if not history and history_csv.is_file():
        history = _numeric_history_from_csv(history_csv)
    if not history and stage_root.name == "dlc_model":
        learning_files = sorted(
            (config.output_dir / "training" / "dlc_project").rglob("learning_stats.csv")
        )
        if learning_files:
            # DLC 2.2.x 的 learning_stats.csv 无表头：iteration, loss, learning_rate。
            history = []
            with learning_files[-1].open(newline="", encoding="utf-8") as handle:
                for row in csv.reader(handle):
                    if len(row) >= 3:
                        history.append(
                            {
                                "iteration": float(row[0]),
                                "loss": float(row[1]),
                                "learning_rate": float(row[2]),
                            }
                        )
    if not history:
        raise RuntimeError(f"训练阶段缺少可绘制的真实 history: {stage_root}")

    numeric_keys = []
    for key in history[0]:
        if all(isinstance(row.get(key), (int, float)) for row in history):
            numeric_keys.append(key)
    x_key = next((key for key in ("iteration", "epoch") if key in numeric_keys), None)
    x = np.asarray(
        [row[x_key] for row in history] if x_key else range(len(history)), dtype=float
    )
    loss_keys = [key for key in numeric_keys if "loss" in key.lower()][:6]
    metric_keys = [
        key for key in numeric_keys
        if key not in loss_keys and key != x_key
        and any(token in key.lower() for token in ("acc", "lr", "error"))
    ][:6]
    if not loss_keys and not metric_keys:
        metric_keys = [key for key in numeric_keys if key != x_key][:6]
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
    for key in loss_keys:
        axes[0].plot(x, [row[key] for row in history], marker="o", label=key)
    for key in metric_keys:
        axes[1].plot(x, [row[key] for row in history], marker="o", label=key)
    axes[0].set_title(f"Training losses ({len(history)} recorded steps)")
    axes[1].set_title("Validation / optimization metrics")
    for axis in axes:
        axis.set_xlabel(x_key or "record")
        axis.grid(alpha=0.25)
        if axis.lines:
            axis.legend(fontsize=8)
        else:
            axis.text(0.5, 0.5, "No metric in this category", ha="center", va="center",
                      transform=axis.transAxes)
    output = visual_root / "training_curves.png"
    save_figure(figure, output)
    return [output]


def _visualize_yolact_pseudo(
    config: PipelineConfig, stage_root: Path, visual_root: Path, settings: dict[str, Any]
) -> list[Path]:
    video = stage_root / "yolact_tracks.mp4"
    if not video.is_file() or video.stat().st_size == 0:
        raise RuntimeError(f"YOLACT伪标签缺少可查看跟踪视频: {video}")
    return [video]


SPECIALIZED: dict[str, Callable[..., list[Path]]] = {
    "preflight": _visualize_preflight,
    "sync_check": _visualize_sync,
    "segmentation": _visualize_segmentation,
    "pose2d": _visualize_pose2d,
    "reconstruction": _visualize_reconstruction,
    "identity": _visualize_identity,
    "quality_report": _visualize_quality,
    "social_features": _visualize_social,
    "behavior_l1": _visualize_l1,
    "behavior_l2_init": _visualize_l2_init,
    "behavior_l2_aca": _visualize_l2_aca,
    "behavior_map": _visualize_behavior_map,
    "behavior_consensus": _visualize_behavior_consensus,
    "yolact_pseudo": _visualize_yolact_pseudo,
    "reid_manifest": _visualize_reid_manifest,
    "yolact_train": _visualize_training_curve,
    "vistr_train": _visualize_training_curve,
    "reid_train": _visualize_training_curve,
    "dlc_train": _visualize_training_curve,
}


def generate_stage_visualizations(
    config: PipelineConfig, stage: str, *, force: bool = False
) -> dict[str, Any]:
    """生成一个阶段的全部可视化，并返回可机器校验的 manifest。

    当 ``visualization.required=true`` 时，图片/视频缺失会抛出异常，使统一流水线
    返回非零。这保证“有 status.json 但人看不到结果”的情况不会再被当作完成。
    """

    settings = _settings(config)
    if not settings["enabled"]:
        if settings["required"]:
            raise RuntimeError("visualization.required=true 时不能禁用 visualization.enabled")
        return {"success": True, "enabled": False, "stage": stage, "output_files": []}
    stage_root = _stage_root(config, stage)
    # 使用外部分割/姿态结果时，本项目可能没有对应 stage 目录。此时只在当前
    # output_dir 下新建可视化目录，原始外部数据仍保持只读。
    if not stage_root.is_dir() and stage in {"segmentation", "pose2d"}:
        stage_root.mkdir(parents=True, exist_ok=True)
    if not stage_root.is_dir():
        raise RuntimeError(f"可视化所需阶段目录不存在: {stage_root}")
    visual_root = stage_root / "visualizations"
    visual_root.mkdir(parents=True, exist_ok=True)
    manifest_path = visual_root / "visualization_manifest.json"
    if not force and manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        previous_paths = [stage_root / value for value in previous.get("output_files", [])]
        if previous.get("success") is True:
            assert_visual_files(previous_paths)
            print(f"resume: validated {stage} visualizations")
            return previous
    started = time.time()
    outputs = [_summary_card(stage_root, visual_root, stage)]
    if stage in SPECIALIZED:
        outputs.extend(SPECIALIZED[stage](config, stage_root, visual_root, settings))
    else:
        outputs.extend(_visualize_training_generic(config, stage_root, visual_root, settings))
        # yolact_pseudo 已由官方入口生成跟踪视频，把它纳入统一清单。
        for candidate in (stage_root / "yolact_tracks.mp4",):
            if candidate.is_file() and candidate.stat().st_size:
                outputs.append(candidate)
    outputs = list(dict.fromkeys(outputs))
    assert_visual_files(outputs)
    manifest = {
        "success": True,
        "stage": stage,
        "stage_root": str(stage_root),
        "generated_at": time.time(),
        "elapsed_seconds": time.time() - started,
        "settings": settings,
        "output_files": [str(path.relative_to(stage_root)) for path in outputs],
    }
    atomic_json(manifest_path, manifest)
    return manifest
