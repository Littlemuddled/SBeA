"""独立验证所有阶段的可视化 manifest 和实际媒体解码。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2

from .common import VISUAL_SUFFIXES, atomic_json


def _safe_declared_path(stage_root: Path, relative: str) -> Path:
    """解析 manifest 路径，并禁止用 ``..`` 逃出当前阶段目录。"""

    stage_resolved = stage_root.resolve()
    target = (stage_root / relative).resolve()
    try:
        target.relative_to(stage_resolved)
    except ValueError as error:
        raise RuntimeError(f"可视化路径逃出阶段目录: {relative}") from error
    return target


def _validate_image(path: Path, minimum_std: float) -> dict[str, Any]:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise RuntimeError(f"图片无法解码: {path}")
    standard_deviation = float(image.std())
    if standard_deviation < minimum_std:
        raise RuntimeError(
            f"图片几乎为常量，疑似空结果: {path}, std={standard_deviation:.6f}"
        )
    return {
        "kind": "image",
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "visual_std": standard_deviation,
    }


def _validate_video(path: Path, minimum_std: float) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"视频无法打开: {path}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if frame_count < 1 or width < 1 or height < 1 or fps <= 0:
        capture.release()
        raise RuntimeError(
            f"视频元数据无效: {path}, frames={frame_count}, size={width}x{height}, fps={fps}"
        )
    # 首、中、末三处都实际解码，避免只有文件头可读或写到一半的损坏视频。
    sample_indices = sorted({0, frame_count // 2, frame_count - 1})
    deviations = []
    for frame_index in sample_indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok or frame is None or frame.size == 0:
            capture.release()
            raise RuntimeError(f"视频第 {frame_index} 帧无法解码: {path}")
        deviations.append(float(frame.std()))
    capture.release()
    if min(deviations) < minimum_std:
        raise RuntimeError(
            f"视频采样帧几乎为常量，疑似空结果: {path}, std={deviations}"
        )
    return {
        "kind": "video",
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "fps": fps,
        "sample_visual_std": deviations,
    }


def validate_visual_outputs(
    output_dir: Path,
    *,
    required_stages: list[str] | None = None,
    minimum_bytes: int = 1024,
    minimum_std: float = 1.0,
    output_json: Path | None = None,
) -> dict[str, Any]:
    """扫描推理/训练阶段，独立打开每个 manifest 声明的 PNG/MP4。"""

    output_dir = output_dir.expanduser().resolve()
    manifests = sorted((output_dir / "stages").glob("*/visualizations/visualization_manifest.json"))
    manifests += sorted((output_dir / "training").glob("*/visualizations/visualization_manifest.json"))
    if not manifests:
        raise RuntimeError(f"没有找到 visualization_manifest.json: {output_dir}")
    rows = []
    observed_stages = []
    for manifest_path in manifests:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("success") is not True:
            raise RuntimeError(f"可视化 manifest 未成功: {manifest_path}")
        stage = str(manifest.get("stage", ""))
        if not stage:
            raise RuntimeError(f"可视化 manifest 缺少 stage: {manifest_path}")
        observed_stages.append(stage)
        stage_root = manifest_path.parents[1]
        declared = manifest.get("output_files")
        if not isinstance(declared, list) or not declared:
            raise RuntimeError(f"可视化 manifest 未声明文件: {manifest_path}")
        for relative in declared:
            path = _safe_declared_path(stage_root, str(relative))
            if path.suffix.lower() not in VISUAL_SUFFIXES:
                raise RuntimeError(f"manifest 声明了非媒体文件: {path}")
            if not path.is_file() or path.stat().st_size < minimum_bytes:
                raise RuntimeError(
                    f"媒体文件缺失或过小: {path}, minimum_bytes={minimum_bytes}"
                )
            metrics = (
                _validate_video(path, minimum_std)
                if path.suffix.lower() in {".mp4", ".avi"}
                else _validate_image(path, minimum_std)
            )
            rows.append(
                {
                    "stage": stage,
                    "path": str(path),
                    "bytes": int(path.stat().st_size),
                    **metrics,
                }
            )
    if len(set(observed_stages)) != len(observed_stages):
        raise RuntimeError(f"发现重复阶段可视化 manifest: {observed_stages}")
    missing = sorted(set(required_stages or []) - set(observed_stages))
    if missing:
        raise RuntimeError(f"缺少必需阶段可视化: {missing}")
    summary = {
        "success": True,
        "output_dir": str(output_dir),
        "stage_count": len(observed_stages),
        "stages": observed_stages,
        "file_count": len(rows),
        "image_count": sum(item["kind"] == "image" for item in rows),
        "video_count": sum(item["kind"] == "video" for item in rows),
        "minimum_bytes_observed": min(item["bytes"] for item in rows),
        "files": rows,
    }
    if output_json is not None:
        atomic_json(output_json, summary)
    return summary
