#!/usr/bin/env python3
"""Hard preflight checks for configured multi-view videos and calibration."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.calibration import load_calibration
from sbea_linux.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def camera_center(projection: np.ndarray) -> np.ndarray:
    if projection.shape != (3, 4) or np.linalg.matrix_rank(projection) != 3:
        raise RuntimeError(f"Degenerate projection matrix shape/rank: {projection.shape}")
    _, _, vh = np.linalg.svd(projection)
    homogeneous = vh[-1]
    if not np.isfinite(homogeneous).all() or abs(homogeneous[3]) < 1e-12:
        raise RuntimeError("Calibration camera center is non-finite or at infinity")
    return homogeneous[:3] / homogeneous[3]


def decode_fourcc(value: float) -> str:
    """Convert OpenCV's numeric FOURCC metadata to a readable four-byte code."""
    integer = int(value)
    characters = "".join(chr((integer >> (8 * index)) & 0xFF) for index in range(4))
    if not characters or any(ord(character) < 32 or ord(character) > 126 for character in characters):
        return f"0x{integer & 0xFFFFFFFF:08x}"
    return characters


def main() -> int:
    args = parse_args()
    config = load_config(args.config, check_inputs=True)
    dataset = config.raw["dataset"]
    configured_fps = float(dataset["fps"])
    fps_tolerance = float(dataset.get("fps_tolerance", 0.05))
    if fps_tolerance < 0:
        raise ValueError("dataset.fps_tolerance must be non-negative")
    frame_start = int(dataset.get("frame_start", 0))
    frame_stop = dataset.get("frame_stop")
    frame_stop = None if frame_stop is None else int(frame_stop)
    require_equal_resolution = bool(dataset.get("require_equal_resolution", False))
    reports = []
    warnings = []
    common_available = None
    for camera in config.cameras:
        video = Path(camera["video"])
        capture = cv2.VideoCapture(str(video))
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open configured camera video: {video}")
        actual_fps = float(capture.get(cv2.CAP_PROP_FPS))
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        codec_fourcc = decode_fourcc(capture.get(cv2.CAP_PROP_FOURCC))
        sync_offset = int(camera.get("sync_offset_frames", 0))
        effective_start = frame_start + sync_offset
        effective_stop = None if frame_stop is None else frame_stop + sync_offset
        if actual_fps <= 0 or total_frames < 1 or width < 1 or height < 1:
            capture.release()
            raise RuntimeError(f"Invalid video metadata for {video}")
        fps_error = abs(actual_fps - configured_fps)
        if fps_error > fps_tolerance:
            capture.release()
            raise RuntimeError(
                f"FPS mismatch for {camera['name']}: actual={actual_fps}, "
                f"configured={configured_fps}, tolerance={fps_tolerance}"
            )
        if effective_start < 0 or effective_start >= total_frames:
            capture.release()
            raise RuntimeError(
                f"Effective start {effective_start} outside {camera['name']} frames={total_frames}"
            )
        if effective_stop is not None and (
            effective_stop <= effective_start or effective_stop > total_frames
        ):
            capture.release()
            raise RuntimeError(
                f"Effective interval [{effective_start},{effective_stop}) outside "
                f"{camera['name']} frames={total_frames}"
            )
        capture.set(cv2.CAP_PROP_POS_FRAMES, effective_start)
        ok, first_frame = capture.read()
        capture.release()
        if not ok or first_frame is None or first_frame.shape[:2] != (height, width):
            raise RuntimeError(f"Cannot decode selected start frame for {camera['name']}")
        available = total_frames - effective_start
        common_available = available if common_available is None else min(common_available, available)
        reports.append({
            "name": str(camera["name"]), "video": str(video),
            "file_size_bytes": video.stat().st_size, "codec_fourcc": codec_fourcc,
            "actual_fps": actual_fps, "configured_fps": configured_fps,
            "fps_absolute_error": fps_error, "width": width, "height": height,
            "total_frames": total_frames, "sync_offset_frames": sync_offset,
            "effective_start": effective_start, "effective_stop": effective_stop,
            "selected_frame_count": (
                available if effective_stop is None else effective_stop - effective_start
            ),
            "calibration_index": int(camera["calibration_index"]),
            "first_frame_mean_bgr": first_frame.mean(axis=(0, 1)).astype(float).tolist(),
        })
    resolutions = {(item["width"], item["height"]) for item in reports}
    if len(resolutions) > 1:
        message = f"Camera resolutions differ: {sorted(resolutions)}"
        if require_equal_resolution:
            raise RuntimeError(message)
        warnings.append(message)

    calibration_config = config.raw["calibration"]
    calibration = load_calibration(
        Path(calibration_config["path"]), str(calibration_config["format"]),
        [int(camera["calibration_index"]) for camera in config.cameras],
        use_distortion=bool(calibration_config["use_distortion"]),
    )
    if calibration.camera_count != len(config.cameras):
        raise RuntimeError(
            f"Calibration cameras {calibration.camera_count} != videos {len(config.cameras)}"
        )
    if not np.isfinite(calibration.projection).all():
        raise RuntimeError("Calibration projection matrices contain non-finite values")
    centers = np.stack([camera_center(matrix) for matrix in calibration.projection])
    pairwise = np.linalg.norm(centers[:, None] - centers[None], axis=2)
    nonzero_distances = pairwise[np.triu_indices(len(centers), k=1)]
    if nonzero_distances.size == 0 or float(nonzero_distances.min()) <= 1e-9:
        raise RuntimeError("Calibration contains duplicate/degenerate camera centers")

    summary = {
        "success": True, "config": str(config.path),
        "camera_count": len(reports), "configured_fps": configured_fps,
        "fps_tolerance": fps_tolerance, "frame_start": frame_start,
        "frame_stop": frame_stop, "common_available_frames": int(common_available),
        "require_equal_resolution": require_equal_resolution,
        "resolutions": [list(value) for value in sorted(resolutions)],
        "videos": reports, "warnings": warnings,
        "calibration": {
            "path": str(calibration_config["path"]),
            "source_format": calibration.source_format,
            "use_distortion": calibration.use_distortion,
            "camera_order": [int(camera["calibration_index"]) for camera in config.cameras],
            "projection_shape": list(calibration.projection.shape),
            "camera_centers": centers.tolist(),
            "minimum_camera_center_distance": float(nonzero_distances.min()),
            "maximum_camera_center_distance": float(nonzero_distances.max()),
        },
        "output_files": ["preflight_summary.json"],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "preflight_summary.json"
    temporary_path = summary_path.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary_path.replace(summary_path)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
