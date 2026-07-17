#!/usr/bin/env python3
"""Diagnose residual frame offsets between configured static-camera videos."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-camera", default=None)
    parser.add_argument("--sample-frame-count", type=int, default=900)
    parser.add_argument("--max-lag-frames", type=int, default=30)
    parser.add_argument("--downscale-width", type=int, default=320)
    parser.add_argument("--smoothing-window", type=int, default=5)
    parser.add_argument("--minimum-peak-correlation", type=float, default=0.15)
    parser.add_argument("--minimum-peak-margin", type=float, default=0.008)
    parser.add_argument("--mismatch-tolerance-frames", type=int, default=1)
    parser.add_argument("--fail-on-confident-mismatch", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.sample_frame_count < 20:
        raise ValueError("sample-frame-count must be at least 20")
    if args.max_lag_frames < 1:
        raise ValueError("max-lag-frames must be positive")
    if args.sample_frame_count <= 4 * args.max_lag_frames:
        raise ValueError("sample-frame-count must exceed four times max-lag-frames")
    if args.downscale_width < 64:
        raise ValueError("downscale-width must be at least 64")
    if args.smoothing_window < 1 or args.smoothing_window % 2 == 0:
        raise ValueError("smoothing-window must be a positive odd integer")
    if not -1 <= args.minimum_peak_correlation <= 1:
        raise ValueError("minimum-peak-correlation must be in [-1,1]")
    if args.minimum_peak_margin < 0:
        raise ValueError("minimum-peak-margin must be non-negative")
    if args.mismatch_tolerance_frames < 0:
        raise ValueError("mismatch-tolerance-frames must be non-negative")


def selected_frame_count(dataset: dict, camera: dict, total_frames: int) -> int:
    start = int(dataset.get("frame_start", 0)) + int(camera.get("sync_offset_frames", 0))
    configured_stop = dataset.get("frame_stop")
    stop = total_frames if configured_stop is None else int(configured_stop) + int(
        camera.get("sync_offset_frames", 0)
    )
    if start < 0 or stop <= start or stop > total_frames:
        raise RuntimeError(
            f"Invalid configured interval [{start},{stop}) for {camera['name']} "
            f"with {total_frames} frames"
        )
    return stop - start


def motion_signal(
    video: Path,
    start_frame: int,
    frame_count: int,
    downscale_width: int,
) -> np.ndarray:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    previous = None
    values: list[float] = []
    try:
        for frame_index in range(frame_count):
            ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError(
                    f"Decode failed for {video} at source frame {start_frame + frame_index}"
                )
            scale = downscale_width / frame.shape[1]
            height = max(1, int(round(frame.shape[0] * scale)))
            gray = cv2.cvtColor(
                cv2.resize(frame, (downscale_width, height), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2GRAY,
            ).astype(np.float32)
            if previous is not None:
                difference = np.abs(gray - previous)
                threshold = np.percentile(difference, 95.0)
                active = difference[difference >= threshold]
                values.append(float(active.mean()) if active.size else 0.0)
            previous = gray
    finally:
        capture.release()
    signal = np.asarray(values, dtype=np.float64)
    if not np.isfinite(signal).all() or signal.size != frame_count - 1:
        raise RuntimeError(f"Invalid motion signal extracted from {video}")
    return signal


def smooth_and_standardize(signal: np.ndarray, window: int) -> np.ndarray:
    if window > 1:
        kernel = np.ones(window, dtype=np.float64) / window
        signal = np.convolve(signal, kernel, mode="same")
    centered = signal - np.median(signal)
    scale = np.std(centered)
    if not np.isfinite(scale) or scale < 1e-8:
        raise RuntimeError("Motion signal has insufficient variation for synchronization")
    return centered / scale


def lag_correlations(reference: np.ndarray, target: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    if reference.shape != target.shape:
        raise ValueError("Reference and target motion signals must have equal length")
    lags = np.arange(-max_lag, max_lag + 1, dtype=np.int64)
    correlations = np.empty(lags.size, dtype=np.float64)
    for index, lag in enumerate(lags):
        if lag < 0:
            x = reference[-lag:]
            y = target[:lag]
        elif lag > 0:
            x = reference[:-lag]
            y = target[lag:]
        else:
            x = reference
            y = target
        denominator = np.linalg.norm(x) * np.linalg.norm(y)
        correlations[index] = float(np.dot(x, y) / denominator) if denominator > 0 else np.nan
    if not np.isfinite(correlations).all():
        raise RuntimeError("Non-finite lag correlation encountered")
    return lags, correlations


def peak_metrics(lags: np.ndarray, correlations: np.ndarray) -> tuple[int, float, float]:
    peak_index = int(np.argmax(correlations))
    peak_lag = int(lags[peak_index])
    peak = float(correlations[peak_index])
    separated = np.abs(lags - peak_lag) > 2
    second = float(np.max(correlations[separated])) if separated.any() else -1.0
    return peak_lag, peak, peak - second


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    args = parse_args()
    validate_args(args)
    config = load_config(args.config, check_inputs=True)
    dataset = config.raw["dataset"]
    camera_names = [str(camera["name"]) for camera in config.cameras]
    reference_name = args.reference_camera or camera_names[0]
    if reference_name not in camera_names:
        raise ValueError(f"Unknown reference camera {reference_name!r}; choices={camera_names}")
    reference_index = camera_names.index(reference_name)

    totals: list[int] = []
    for camera in config.cameras:
        capture = cv2.VideoCapture(str(camera["video"]))
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open video: {camera['video']}")
        totals.append(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        capture.release()
    available = [
        selected_frame_count(dataset, camera, total)
        for camera, total in zip(config.cameras, totals)
    ]
    frame_count = min(args.sample_frame_count, min(available))
    if frame_count <= 4 * args.max_lag_frames:
        raise RuntimeError(
            f"Only {frame_count} common selected frames; need more than "
            f"{4 * args.max_lag_frames} for max lag {args.max_lag_frames}"
        )

    raw_signals: list[np.ndarray] = []
    normalized_signals: list[np.ndarray] = []
    for camera in config.cameras:
        start = int(dataset.get("frame_start", 0)) + int(camera.get("sync_offset_frames", 0))
        signal = motion_signal(
            Path(camera["video"]), start, frame_count, args.downscale_width
        )
        raw_signals.append(signal)
        normalized_signals.append(smooth_and_standardize(signal, args.smoothing_window))

    reference = normalized_signals[reference_index]
    reports = []
    confident_mismatches = []
    all_correlations = []
    common_lags = None
    for index, (camera, signal) in enumerate(zip(config.cameras, normalized_signals)):
        lags, correlations = lag_correlations(reference, signal, args.max_lag_frames)
        common_lags = lags
        all_correlations.append(correlations)
        peak_lag, peak, margin = peak_metrics(lags, correlations)
        configured_offset = int(camera.get("sync_offset_frames", 0))
        suggested_offset = configured_offset + peak_lag
        confident = (
            peak >= args.minimum_peak_correlation
            and margin >= args.minimum_peak_margin
        )
        mismatch = abs(peak_lag) > args.mismatch_tolerance_frames
        if index != reference_index and confident and mismatch:
            confident_mismatches.append(str(camera["name"]))
        reports.append({
            "name": str(camera["name"]),
            "is_reference": index == reference_index,
            "configured_sync_offset_frames": configured_offset,
            "residual_lag_frames": peak_lag,
            "suggested_sync_offset_frames": suggested_offset,
            "peak_correlation": peak,
            "peak_margin_outside_two_frames": margin,
            "confident": confident,
            "mismatch": mismatch,
        })

    summary = {
        "success": not (args.fail_on_confident_mismatch and confident_mismatches),
        "diagnostic_only": not args.fail_on_confident_mismatch,
        "config": str(config.path),
        "reference_camera": reference_name,
        "sample_frame_count": frame_count,
        "motion_sample_count": frame_count - 1,
        "max_lag_frames": args.max_lag_frames,
        "downscale_width": args.downscale_width,
        "smoothing_window": args.smoothing_window,
        "minimum_peak_correlation": args.minimum_peak_correlation,
        "minimum_peak_margin": args.minimum_peak_margin,
        "mismatch_tolerance_frames": args.mismatch_tolerance_frames,
        "confident_mismatch_cameras": confident_mismatches,
        "cameras": reports,
        "lag_convention": (
            "positive residual means target content is delayed and its configured "
            "sync_offset_frames should be increased"
        ),
        "output_files": ["sync_summary.json", "sync_diagnostics.npz"],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = args.output_dir / "sync_diagnostics.npz"
    temporary_npz = npz_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary_npz,
        raw_motion_signals=np.stack(raw_signals),
        normalized_motion_signals=np.stack(normalized_signals),
        lags=common_lags,
        correlations=np.stack(all_correlations),
        camera_names=np.asarray(camera_names),
    )
    temporary_npz.replace(npz_path)
    atomic_json(args.output_dir / "sync_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))
    if args.fail_on_confident_mismatch and confident_mismatches:
        raise RuntimeError(
            "Confident residual synchronization mismatch: "
            + ", ".join(confident_mismatches)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
