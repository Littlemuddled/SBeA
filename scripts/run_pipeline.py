#!/usr/bin/env python3
"""Config-driven, resumable Linux entry point for migrated SBeA stages."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.config import ConfigurationError, PipelineConfig, load_config
from sbea_linux.provenance import (
    configuration_fingerprint,
    external_input_fingerprints,
    external_input_fingerprint_sha256,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default=None, help="Override inference.device, e.g. cuda:0")
    parser.add_argument(
        "--stages", help=(
            "Comma-separated stages; implemented: "
            "yolact_pseudo,yolact_dataset,yolact_train,coca_dataset,vistr_train,"
            "reid_manifest,reid_train,"
            "dlc_dataset,dlc_train,"
            "preflight,sync_check,segmentation,pose2d,reconstruction,identity,quality_report,"
            "social_features,"
            "behavior_l1,behavior_l2_init,behavior_l2_aca,behavior_map"
        )
    )
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--skip-input-existence-check", action="store_true")
    return parser.parse_args()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def checked_summary(path: Path, expected: dict[str, Any]) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Expected non-empty stage summary: {path}")
    summary = json.loads(path.read_text(encoding="utf-8"))
    for key, value in expected.items():
        if summary.get(key) != value:
            raise RuntimeError(f"Invalid {path}: {key}={summary.get(key)!r}, expected {value!r}")
    return summary


def checked_output_files(root: Path, summary: dict[str, Any]) -> None:
    output_files = summary.get("output_files")
    if not isinstance(output_files, list) or not output_files:
        raise RuntimeError(f"Summary does not declare output_files: {root}")
    for relative in output_files:
        path = root / str(relative)
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Expected non-empty stage output: {path}")


def run_command(command: list[str], log_path: Path, environment: dict[str, str] | None = None) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write("command=" + " ".join(command) + "\n")
        log.flush()
        subprocess.run(
            command,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            env=environment,
        )


def requested_frame_count(config: PipelineConfig) -> int | None:
    dataset = config.raw["dataset"]
    start = int(dataset.get("frame_start", 0))
    stop = dataset.get("frame_stop")
    if stop is None:
        return None
    stop = int(stop)
    if stop <= start:
        raise ConfigurationError("dataset.frame_stop must be greater than frame_start")
    return stop - start


def run_preflight(config: PipelineConfig, resume: bool) -> None:
    stage_root = config.output_dir / "stages" / "preflight"
    status_path = stage_root / "status.json"
    summary_path = stage_root / "preflight_summary.json"
    expected = {"success": True, "camera_count": len(config.cameras)}
    if resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("success") is True:
            summary = checked_summary(summary_path, expected)
            checked_output_files(stage_root, summary)
            print("resume: validated dataset preflight")
            return
    command = [
        sys.executable, str(ROOT / "scripts" / "preflight_dataset.py"),
        "--config", str(config.path), "--output-dir", str(stage_root),
    ]
    started = time.time()
    run_command(command, stage_root / "logs" / "preflight.log")
    summary = checked_summary(summary_path, expected)
    checked_output_files(stage_root, summary)
    atomic_json(status_path, {"success": True, "started_at": started,
                              "finished_at": time.time(), "summary": str(summary_path)})


def run_sync_check(config: PipelineConfig, resume: bool) -> None:
    stage_root = config.output_dir / "stages" / "sync_check"
    status_path = stage_root / "status.json"
    summary_path = stage_root / "sync_summary.json"
    settings = config.raw["dataset"].get("sync_diagnostics", {})
    reference = str(settings.get("reference_camera", config.cameras[0]["name"]))
    expected = {"success": True, "reference_camera": reference}
    if resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("success") is True:
            summary = checked_summary(summary_path, expected)
            checked_output_files(stage_root, summary)
            print("resume: validated multiview synchronization diagnostics")
            return
    command = [
        sys.executable, str(ROOT / "scripts" / "check_multiview_sync.py"),
        "--config", str(config.path), "--output-dir", str(stage_root),
        "--reference-camera", reference,
        "--sample-frame-count", str(int(settings.get("sample_frame_count", 900))),
        "--max-lag-frames", str(int(settings.get("max_lag_frames", 30))),
        "--downscale-width", str(int(settings.get("downscale_width", 320))),
        "--smoothing-window", str(int(settings.get("smoothing_window", 5))),
        "--minimum-peak-correlation",
        str(float(settings.get("minimum_peak_correlation", 0.15))),
        "--minimum-peak-margin", str(float(settings.get("minimum_peak_margin", 0.008))),
        "--mismatch-tolerance-frames",
        str(int(settings.get("mismatch_tolerance_frames", 1))),
    ]
    if bool(settings.get("fail_on_confident_mismatch", True)):
        command.append("--fail-on-confident-mismatch")
    started = time.time()
    run_command(command, stage_root / "logs" / "sync_check.log")
    summary = checked_summary(summary_path, expected)
    checked_output_files(stage_root, summary)
    atomic_json(status_path, {"success": True, "started_at": started,
                              "finished_at": time.time(), "summary": str(summary_path)})


def camera_start_frame(config: PipelineConfig, camera: dict[str, Any]) -> int:
    start = int(config.raw["dataset"].get("frame_start", 0)) + int(
        camera.get("sync_offset_frames", 0)
    )
    if start < 0:
        raise ConfigurationError(
            f"Effective start frame is negative for camera {camera['name']}: {start}"
        )
    return start


def configured_input_path(
    config: PipelineConfig, key: str, default: Path
) -> Path:
    value = config.raw.get("inputs", {}).get(key)
    return default if value is None else Path(value)


def run_segmentation(config: PipelineConfig, device: str, resume: bool) -> None:
    stage_root = config.output_dir / "stages" / "segmentation"
    status_path = stage_root / "status.json"
    checkpoint = Path(config.raw["models"]["segmentation"]["checkpoint"])
    maximum = requested_frame_count(config)
    clip_length = int(config.raw.get("inference", {}).get("segmentation_clip_length", 9))
    if maximum is not None and maximum % clip_length:
        raise ConfigurationError(
            f"Requested {maximum} frames is not divisible by VisTR clip length {clip_length}"
        )
    if resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("success") is True:
            for camera in config.cameras:
                summary = stage_root / camera["name"] / f"{Path(camera['video']).stem}-vistr-summary.json"
                checked_summary(summary, {"instance_count": config.raw["dataset"]["animal_count"]})
            print("resume: validated segmentation outputs")
            return
    started = time.time()
    summaries = []
    for camera in config.cameras:
        output = stage_root / camera["name"]
        command = [
            sys.executable,
            str(ROOT / "scripts" / "run_official_vistr_video.py"),
            "--repo", str(ROOT),
            "--checkpoint", str(checkpoint),
            "--video", str(camera["video"]),
            "--output-dir", str(output),
            "--device", device,
        ]
        if maximum is not None:
            command += ["--max-frames", str(maximum)]
        command += ["--start-frame", str(camera_start_frame(config, camera))]
        run_command(command, stage_root / "logs" / f"{camera['name']}.log")
        summary_path = output / f"{Path(camera['video']).stem}-vistr-summary.json"
        summaries.append(
            checked_summary(summary_path, {"instance_count": config.raw["dataset"]["animal_count"]})
        )
    atomic_json(status_path, {"success": True, "started_at": started, "finished_at": time.time(),
                              "camera_count": len(summaries)})


def run_pose2d(config: PipelineConfig, device: str, resume: bool) -> None:
    stage_root = config.output_dir / "stages" / "pose2d"
    segmentation_root = configured_input_path(
        config, "segmentation_root", config.output_dir / "stages" / "segmentation"
    )
    status_path = stage_root / "status.json"
    maximum = requested_frame_count(config)
    expected = {"instance_count": config.raw["dataset"]["animal_count"],
                "keypoint_count": len(config.keypoints)}
    if resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("success") is True:
            for camera in config.cameras:
                checked_summary(stage_root / camera["name"] / "dlc_video_summary.json", expected)
            print("resume: validated pose2d outputs")
            return
    prefix = config.raw["models"]["pose"]["checkpoint_prefix"]
    environment = os.environ.copy()
    tensorflow_library_dirs = [
        Path(sys.prefix) / "lib",
        Path(sys.prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
        / "torch"
        / "lib",
    ]
    existing_library_path = environment.get("LD_LIBRARY_PATH")
    environment["LD_LIBRARY_PATH"] = os.pathsep.join(
        [str(path) for path in tensorflow_library_dirs if path.is_dir()]
        + ([existing_library_path] if existing_library_path else [])
    )
    if device.startswith("cuda:"):
        environment["CUDA_VISIBLE_DEVICES"] = device.split(":", 1)[1]
    started = time.time()
    for camera in config.cameras:
        stem = Path(camera["video"]).stem
        segmentation_json = segmentation_root / camera["name"] / f"{stem}-correctedresult.json"
        if not segmentation_json.is_file():
            raise RuntimeError(f"Missing validated segmentation input: {segmentation_json}")
        command = [
            sys.executable,
            str(ROOT / "scripts" / "run_official_dlc_video.py"),
            "--checkpoint-prefix", str(prefix),
            "--video", str(camera["video"]),
            "--segmentation-json", str(segmentation_json),
            "--output-dir", str(stage_root / camera["name"]),
            "--batch-size", str(config.raw.get("inference", {}).get("batch_size", 1)),
            "--keypoint-names", ",".join(config.keypoints),
        ]
        if maximum is not None:
            command += ["--max-frames", str(maximum)]
        command += ["--start-frame", str(camera_start_frame(config, camera))]
        run_command(command, stage_root / "logs" / f"{camera['name']}.log", environment)
        checked_summary(stage_root / camera["name"] / "dlc_video_summary.json", expected)
    atomic_json(status_path, {"success": True, "started_at": started, "finished_at": time.time(),
                              "camera_count": len(config.cameras),
                              "segmentation_root": str(segmentation_root)})


def run_reconstruction(config: PipelineConfig, resume: bool) -> None:
    stage_root = config.output_dir / "stages" / "reconstruction"
    status_path = stage_root / "status.json"
    identity = config.raw.get("identity", {})
    pose_root = configured_input_path(
        config, "pose_root", config.output_dir / "stages" / "pose2d"
    )
    stem = str(config.raw["dataset"].get("output_stem", config.raw["project"]["name"]))
    summary_path = stage_root / f"{stem}-reconstruction-summary.json"
    expected = {
        "camera_count": len(config.cameras),
        "animal_count": config.raw["dataset"]["animal_count"],
        "keypoint_count": len(config.keypoints),
    }
    if resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("success") is True:
            checked_summary(summary_path, expected)
            print("resume: validated reconstruction outputs")
            return
    ground_names = config.raw.get("arena", {}).get("ground_keypoints", [])
    if not ground_names:
        ground_names = [name for name in config.keypoints if "claw" in name or "paw" in name]
    if len(ground_names) < 3 or not set(ground_names) <= set(config.keypoints):
        raise ConfigurationError("arena.ground_keypoints must name at least three configured keypoints")
    ground_indices = [config.keypoints.index(name) for name in ground_names]
    identity_source = identity.get("source")
    if identity_source == "provided_csv":
        corrected_csv = Path(identity["corrected_csv"])
        track_order = [int(value) for value in identity["csv_track_order"]]
        identity_note = "Official/provided corrected identity baseline"
    elif identity_source == "model":
        first_camera = config.cameras[0]["name"]
        pose_summary = checked_summary(
            pose_root / first_camera / "dlc_video_summary.json",
            {
                "instance_count": config.raw["dataset"]["animal_count"],
                "keypoint_count": len(config.keypoints),
            },
        )
        frame_count = int(pose_summary["frame_count"])
        corrected_csv = stage_root / "provisional_identity.csv"
        corrected_csv.parent.mkdir(parents=True, exist_ok=True)
        with corrected_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(range(config.raw["dataset"]["animal_count"]))
            writer.writerows(
                [config.raw["dataset"]["animal_ids"]] * frame_count
            )
        track_order = list(range(config.raw["dataset"]["animal_count"]))
        identity_note = (
            "Provisional track labels used only to emit geometry; final model-id3d is written "
            "by the identity stage"
        )
    else:
        raise ConfigurationError("identity.source must be model or provided_csv")
    command = [
        sys.executable,
        str(ROOT / "scripts" / "reconstruct_official_30s.py"),
        "--pose-root", str(pose_root),
        "--calibration", str(config.raw["calibration"]["path"]),
        "--calibration-format", str(config.raw["calibration"]["format"]),
        "--corrected-identity-csv", str(corrected_csv),
        "--output-dir", str(stage_root),
        "--score-threshold", str(config.raw["pose"]["score_threshold"]),
        "--camera-names", ",".join(camera["name"] for camera in config.cameras),
        "--camera-matrix-order", ",".join(str(camera["calibration_index"]) for camera in config.cameras),
        "--identity-csv-track-order", ",".join(map(str, track_order)),
        "--identity-source-note", identity_note,
        "--ground-keypoint-indices", ",".join(map(str, ground_indices)),
        "--output-stem", stem,
        "--triangulation-mode", str(
            config.raw.get("inference", {}).get("triangulation_mode", "linear")
        ),
        "--robust-reprojection-threshold-px", str(
            config.raw.get("inference", {}).get(
                "robust_reprojection_threshold_px", 45.0
            )
        ),
        "--robust-min-views", str(
            config.raw.get("inference", {}).get("triangulation_min_views", 2)
        ),
        "--max-mean-reprojection", str(
            config.raw.get("inference", {}).get("max_mean_reprojection_px", 100.0)
        ),
        "--cross-view-matching-mode", str(
            config.raw.get("inference", {}).get("cross_view_matching_mode", "auto")
        ),
        "--cross-view-matching-max-exhaustive-candidates", str(
            config.raw.get("inference", {}).get(
                "cross_view_matching_max_exhaustive_candidates", 4096
            )
        ),
        "--cross-view-matching-beam-width", str(
            config.raw.get("inference", {}).get("cross_view_matching_beam_width", 128)
        ),
        "--cross-view-matching-min-cameras-before-prune", str(
            config.raw.get("inference", {}).get(
                "cross_view_matching_min_cameras_before_prune",
                min(3, len(config.cameras)),
            )
        ),
    ]
    if bool(
        config.raw.get("inference", {}).get(
            "cross_view_matching_allow_unsafe_exhaustive", False
        )
    ):
        command.append("--cross-view-matching-allow-unsafe-exhaustive")
    if bool(config.raw["calibration"].get("use_distortion", False)):
        command.append("--use-distortion")
    official_id3d = identity.get("official_id3d")
    if official_id3d:
        command += ["--official-id3d", str(official_id3d)]
    started = time.time()
    run_command(command, stage_root / "logs" / "reconstruction.log")
    summary = checked_summary(summary_path, expected)
    if summary.get("nan_count") != 0:
        raise RuntimeError(f"Reconstruction contains NaN: {summary.get('nan_count')}")
    atomic_json(status_path, {"success": True, "started_at": started, "finished_at": time.time(),
                              "summary": str(summary_path), "pose_root": str(pose_root)})


def run_identity(config: PipelineConfig, device: str, resume: bool) -> None:
    identity = config.raw.get("identity", {})
    if identity.get("source") != "model":
        raise ConfigurationError("identity stage requires identity.source: model")
    stage_root = config.output_dir / "stages" / "identity"
    status_path = stage_root / "status.json"
    summary_path = stage_root / "identity_summary.json"
    maximum = requested_frame_count(config)
    expected = {
        "camera_count": len(config.cameras),
        "track_count": config.raw["dataset"]["animal_count"],
    }
    if resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("success") is True:
            checked_summary(summary_path, expected)
            print("resume: validated identity outputs")
            return
    stem = str(config.raw["dataset"].get("output_stem", config.raw["project"]["name"]))
    segmentation_root = configured_input_path(
        config, "segmentation_root", config.output_dir / "stages" / "segmentation"
    )
    reconstruction_npz = configured_input_path(
        config,
        "reconstruction_npz",
        config.output_dir / "stages" / "reconstruction" / f"{stem}-reconstruction.npz",
    )
    if not reconstruction_npz.is_file():
        raise RuntimeError(f"Missing reconstruction mapping: {reconstruction_npz}")
    videos = [str(camera["video"]) for camera in config.cameras]
    segmentations = [
        str(
            segmentation_root
            / camera["name"]
            / f"{Path(camera['video']).stem}-correctedresult.json"
        )
        for camera in config.cameras
    ]
    command = [
        sys.executable,
        str(ROOT / "scripts" / "predict_reid_tracks.py"),
        "--videos", *videos,
        "--segmentations", *segmentations,
        "--reconstruction-npz", str(reconstruction_npz),
        "--checkpoint", str(config.raw["models"]["identity"]["checkpoint"]),
        "--animal-ids", ",".join(map(str, config.raw["dataset"]["animal_ids"])),
        "--class-names", ",".join(map(str, identity["class_names"])),
        "--identity-correction", str(identity.get("correction", "official_forward_fill")),
        "--temporal-motion-scale", str(float(identity.get("temporal_motion_scale", 50.0))),
        "--temporal-motion-weight", str(float(identity.get("temporal_motion_weight", 0.5))),
        "--temporal-switch-penalty",
        str(float(identity.get("temporal_switch_penalty", 1.0))),
        "--temporal-max-states", str(int(identity.get("temporal_max_states", 120))),
        "--temporal-state-mode", str(identity.get("temporal_state_mode", "auto")),
        "--temporal-beam-width", str(int(identity.get("temporal_beam_width", 64))),
        "--temporal-candidate-states", str(
            int(identity.get("temporal_candidate_states", 256))
        ),
        "--coordinate-track-order", ",".join(
            map(
                str,
                identity.get(
                    "coordinate_track_order",
                    range(config.raw["dataset"]["animal_count"]),
                ),
            )
        ),
        "--output-dir", str(stage_root),
        "--output-stem", f"{stem}-model",
        "--device", device,
        "--batch-size", str(config.raw.get("inference", {}).get("identity_batch_size", 32)),
        "--start-frames", ",".join(
            str(camera_start_frame(config, camera)) for camera in config.cameras
        ),
    ]
    if maximum is not None:
        command += ["--max-frames", str(maximum)]
    started = time.time()
    run_command(command, stage_root / "logs" / "identity.log")
    summary = checked_summary(summary_path, expected)
    if summary.get("frame_count") != maximum and maximum is not None:
        raise RuntimeError(
            f"Identity frame_count={summary.get('frame_count')} expected={maximum}"
        )
    model_id3d = stage_root / f"{stem}-model-id3d.mat"
    if not model_id3d.is_file() or model_id3d.stat().st_size == 0:
        raise RuntimeError(f"Missing model identity 3D output: {model_id3d}")
    atomic_json(
        status_path,
        {"success": True, "started_at": started, "finished_at": time.time(),
         "summary": str(summary_path), "model_id3d": str(model_id3d),
         "segmentation_root": str(segmentation_root),
         "reconstruction_npz": str(reconstruction_npz)},
    )


def run_quality_report(config: PipelineConfig, resume: bool) -> None:
    stage_root = config.output_dir / "stages" / "quality_report"
    status_path = stage_root / "status.json"
    summary_path = stage_root / "quality_report.json"
    expected = {
        "success": True,
        "camera_count": len(config.cameras),
        "animal_count": config.raw["dataset"]["animal_count"],
        "keypoint_count": len(config.keypoints),
    }
    if resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("success") is True:
            summary = checked_summary(summary_path, expected)
            checked_output_files(stage_root, summary)
            print("resume: validated numerical and visual quality report")
            return
    stem = str(config.raw["dataset"].get("output_stem", config.raw["project"]["name"]))
    settings = config.raw.get("quality", {})
    reconstruction = Path(
        settings.get(
            "reconstruction_npz",
            config.output_dir / "stages" / "reconstruction" / f"{stem}-reconstruction.npz",
        )
    )
    pose_root = Path(settings.get("pose_root", config.output_dir / "stages" / "pose2d"))
    if not reconstruction.is_file():
        raise RuntimeError(f"Missing reconstruction for quality report: {reconstruction}")
    command = [
        sys.executable, str(ROOT / "scripts" / "generate_quality_report.py"),
        "--config", str(config.path),
        "--reconstruction-npz", str(reconstruction),
        "--pose-root", str(pose_root),
        "--output-dir", str(stage_root),
    ]
    identity_npz = Path(
        settings.get(
            "identity_npz",
            config.output_dir / "stages" / "identity" / "identity_predictions.npz",
        )
    )
    if identity_npz.is_file():
        command += ["--identity-npz", str(identity_npz)]
    started = time.time()
    run_command(command, stage_root / "logs" / "quality_report.log")
    summary = checked_summary(summary_path, expected)
    checked_output_files(stage_root, summary)
    atomic_json(
        status_path,
        {"success": True, "started_at": started, "finished_at": time.time(),
         "summary": str(summary_path)},
    )


def social_selection(config: PipelineConfig) -> list[int]:
    coordinates = config.raw["behavior"]["social_features"]["selected_coordinates"]
    return [
        int(axis in coordinates.get(keypoint, []))
        for keypoint in config.keypoints
        for axis in ("x", "y", "z")
    ]


def behavior_parameters(config: PipelineConfig, section: str) -> dict[str, Any]:
    behavior = config.raw.get("behavior", {})
    if not isinstance(behavior, dict) or not bool(behavior.get("enabled", False)):
        raise ConfigurationError(f"{section} stage requires behavior.enabled: true")
    parameters = behavior.get(section)
    if not isinstance(parameters, dict):
        raise ConfigurationError(f"{section} stage requires behavior.{section} parameters")
    return parameters


def run_social_features(config: PipelineConfig, resume: bool) -> None:
    behavior = config.raw.get("behavior", {})
    if not bool(behavior.get("enabled", False)):
        raise ConfigurationError("social_features stage requires behavior.enabled: true")
    stage_root = config.output_dir / "stages" / "social_features"
    status_path = stage_root / "status.json"
    summary_path = stage_root / "social_features_summary.json"
    expected = {
        "animal_count": config.raw["dataset"]["animal_count"],
        "keypoint_count": len(config.keypoints),
    }
    if resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("success") is True:
            checked_summary(summary_path, expected)
            print("resume: validated social_features outputs")
            return

    stem = str(config.raw["dataset"].get("output_stem", config.raw["project"]["name"]))
    configured_id3d = behavior["social_features"].get("input_id3d")
    if configured_id3d is not None:
        id3d = Path(configured_id3d)
    elif config.raw["identity"]["source"] == "model":
        id3d = config.output_dir / "stages" / "identity" / f"{stem}-model-id3d.mat"
    else:
        id3d = config.output_dir / "stages" / "reconstruction" / f"{stem}-id3d.mat"
    if not id3d.is_file() or id3d.stat().st_size == 0:
        raise RuntimeError(f"Missing non-empty identity 3D input: {id3d}")
    social = behavior["social_features"]
    command = [
        sys.executable,
        str(ROOT / "scripts" / "build_social_features.py"),
        "--id3d", str(id3d),
        "--output-dir", str(stage_root),
        "--fps", str(config.raw["dataset"]["fps"]),
        "--animal-count", str(config.raw["dataset"]["animal_count"]),
        "--keypoint-count", str(len(config.keypoints)),
        "--center-keypoint", str(config.keypoints.index(social["center_keypoint"])),
        "--scale-keypoint", str(config.keypoints.index(social["scale_keypoint"])),
        "--target-length", str(social["target_length"]),
        "--speed-smoothing-span", str(social["speed_smoothing_span"]),
        "--selection", ",".join(map(str, social_selection(config))),
    ]
    started = time.time()
    run_command(command, stage_root / "logs" / "social_features.log")
    summary = checked_summary(summary_path, expected)
    maximum = requested_frame_count(config)
    if maximum is not None and summary.get("frame_count") != maximum:
        raise RuntimeError(
            f"Social feature frame_count={summary.get('frame_count')} expected={maximum}"
        )
    if summary.get("nan_count") != 0 or summary.get("inf_count") != 0:
        raise RuntimeError("Social features contain non-finite values")
    atomic_json(
        status_path,
        {
            "success": True,
            "started_at": started,
            "finished_at": time.time(),
            "summary": str(summary_path),
        },
    )


def run_behavior_l1(config: PipelineConfig, resume: bool) -> None:
    parameters = behavior_parameters(config, "l1")
    stage_root = config.output_dir / "stages" / "behavior_l1"
    status_path = stage_root / "status.json"
    summary_path = stage_root / "l1_summary.json"
    maximum = requested_frame_count(config)
    expected = {"frame_count": maximum} if maximum is not None else {}
    if resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("success") is True:
            summary = checked_summary(summary_path, expected)
            checked_output_files(stage_root, summary)
            print("resume: validated behavior_l1 outputs")
            return
    source = config.output_dir / "stages" / "social_features" / "social_features.npz"
    if not source.is_file() or source.stat().st_size == 0:
        raise RuntimeError(f"Missing non-empty social feature input: {source}")
    command = [
        sys.executable,
        str(ROOT / "scripts" / "decompose_behavior_l1.py"),
        "--social-features", str(source),
        "--output-dir", str(stage_root),
        "--neighbors", str(parameters["neighbors"]),
        "--umap-min-dist", str(parameters["umap_min_dist"]),
        "--cluster-count", str(parameters["cluster_count"]),
        "--kmeans-repetitions", str(parameters["kmeans_repetitions"]),
        "--maximum-segment-length", str(parameters["maximum_segment_length"]),
        "--batch-length", str(parameters["batch_length"]),
        "--random-seed", str(parameters["random_seed"]),
    ]
    started = time.time()
    run_command(command, stage_root / "logs" / "behavior_l1.log")
    summary = checked_summary(summary_path, expected)
    checked_output_files(stage_root, summary)
    if int(summary.get("union_segment_count", 0)) < 1:
        raise RuntimeError("Behavior L1 produced no segments")
    atomic_json(status_path, {"success": True, "started_at": started,
                              "finished_at": time.time(), "summary": str(summary_path)})


def run_behavior_l2_init(config: PipelineConfig, resume: bool) -> None:
    parameters = behavior_parameters(config, "l2")
    stage_root = config.output_dir / "stages" / "behavior_l2_init"
    status_path = stage_root / "status.json"
    summary_path = stage_root / "l2_initial_summary.json"
    if resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("success") is True:
            summary = checked_summary(summary_path, {"success": True})
            for modality in ("movement", "speed", "distance"):
                path = stage_root / f"l2_initial_{modality}.npz"
                if not path.is_file() or path.stat().st_size == 0:
                    raise RuntimeError(f"Missing L2 initialization output: {path}")
            print("resume: validated behavior_l2_init outputs")
            return
    l1_root = config.output_dir / "stages" / "behavior_l1"
    if not (l1_root / "l1_summary.json").is_file():
        raise RuntimeError(f"Missing behavior L1 input: {l1_root}")
    command = [
        sys.executable,
        str(ROOT / "scripts" / "initialize_behavior_l2.py"),
        "--l1-dir", str(l1_root),
        "--output-dir", str(stage_root),
        "--cluster-count", str(parameters["cluster_count"]),
        "--minimum-length", str(parameters["minimum_length"]),
        "--maximum-length", str(parameters["maximum_length"]),
        "--kernel-sigma", str(parameters["kernel_sigma"]),
        "--kmeans-repetitions", str(parameters["kmeans_repetitions"]),
        "--random-seed", str(parameters["random_seed"]),
    ]
    started = time.time()
    run_command(command, stage_root / "logs" / "behavior_l2_init.log")
    summary = checked_summary(summary_path, {"success": True})
    for modality in ("movement", "speed", "distance"):
        path = stage_root / f"l2_initial_{modality}.npz"
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing L2 initialization output: {path}")
    atomic_json(status_path, {"success": True, "started_at": started,
                              "finished_at": time.time(), "summary": str(summary_path)})


def run_behavior_l2_aca(config: PipelineConfig, device: str, resume: bool) -> None:
    parameters = behavior_parameters(config, "l2")
    stage_root = config.output_dir / "stages" / "behavior_l2_aca"
    status_path = stage_root / "status.json"
    summary_path = stage_root / "l2_summary.json"
    maximum = requested_frame_count(config)
    expected: dict[str, Any] = {"success": True}
    if maximum is not None:
        expected["frame_count"] = maximum
    if resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("success") is True:
            summary = checked_summary(summary_path, expected)
            checked_output_files(stage_root, summary)
            print("resume: validated behavior_l2_aca outputs")
            return
    l1_root = config.output_dir / "stages" / "behavior_l1"
    initial_root = config.output_dir / "stages" / "behavior_l2_init"
    command = [
        sys.executable,
        str(ROOT / "scripts" / "refine_behavior_l2_aca.py"),
        "--l1-dir", str(l1_root),
        "--initial-dir", str(initial_root),
        "--output-dir", str(stage_root),
        "--cluster-count", str(parameters["cluster_count"]),
        "--maximum-length", str(parameters["maximum_length"]),
        "--maximum-iterations", str(parameters["maximum_iterations"]),
        "--device", device,
    ]
    started = time.time()
    run_command(command, stage_root / "logs" / "behavior_l2_aca.log")
    summary = checked_summary(summary_path, expected)
    checked_output_files(stage_root, summary)
    if int(summary.get("union_segment_count", 0)) < 1:
        raise RuntimeError("Behavior L2 ACA produced no segments")
    atomic_json(status_path, {"success": True, "started_at": started,
                              "finished_at": time.time(), "summary": str(summary_path)})


def run_behavior_map(config: PipelineConfig, resume: bool) -> None:
    parameters = behavior_parameters(config, "map")
    stage_root = config.output_dir / "stages" / "behavior_map"
    status_path = stage_root / "status.json"
    summary_path = stage_root / "behavior_summary.json"
    maximum = requested_frame_count(config)
    expected = {"frame_count": maximum, "nan_count": 0} if maximum is not None else {"nan_count": 0}
    if resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("success") is True:
            summary = checked_summary(summary_path, expected)
            checked_output_files(stage_root, summary)
            print("resume: validated behavior_map outputs")
            return
    social = config.output_dir / "stages" / "social_features" / "social_features.npz"
    segments = config.output_dir / "stages" / "behavior_l2_aca" / "l2_segments.csv"
    if not social.is_file() or not segments.is_file():
        raise RuntimeError("Behavior map requires social_features.npz and converged l2_segments.csv")
    command = [
        sys.executable,
        str(ROOT / "scripts" / "map_behavior_from_l2.py"),
        "--social-features", str(social),
        "--l2-segments", str(segments),
        "--output-dir", str(stage_root),
        "--random-seed", str(parameters["random_seed"]),
        "--frame-neighbors", str(parameters["frame_neighbors"]),
        "--module-neighbors", str(parameters["module_neighbors"]),
        "--umap-min-dist", str(parameters["umap_min_dist"]),
        "--dtak-sigma", str(parameters["dtak_sigma"]),
        "--density-precision", str(parameters["density_precision"]),
        "--density-sigma", str(parameters["density_sigma"]),
        "--parameter-scope", str(parameters["parameter_scope"]),
    ]
    started = time.time()
    run_command(command, stage_root / "logs" / "behavior_map.log")
    summary = checked_summary(summary_path, expected)
    checked_output_files(stage_root, summary)
    if int(summary.get("cluster_count", 0)) < 1:
        raise RuntimeError("Behavior mapping produced no clusters")
    atomic_json(status_path, {"success": True, "started_at": started,
                              "finished_at": time.time(), "summary": str(summary_path)})


def training_source(config: PipelineConfig) -> tuple[dict[str, Any], int, int]:
    training = config.raw["training"]
    camera = next(
        item for item in config.cameras if item["name"] == training["source_camera"]
    )
    start = int(training["frame_start"]) + int(camera.get("sync_offset_frames", 0))
    count = int(training["frame_count"])
    if start < 0:
        raise ConfigurationError("Training source has a negative effective frame start")
    return camera, start, count


def run_yolact_pseudo(config: PipelineConfig, device: str, resume: bool) -> None:
    camera, start, count = training_source(config)
    parameters = config.raw["training"]["yolact"]
    stage_root = config.output_dir / "training" / "yolact_pseudo"
    status_path = stage_root / "status.json"
    summary_path = stage_root / "yolact_video_summary.json"
    expected = {"success": True, "frame_count": count,
                "animal_count": config.raw["dataset"]["animal_count"]}
    if resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("success") is True:
            summary = checked_summary(summary_path, expected)
            checked_output_files(stage_root, summary)
            print("resume: validated YOLACT pseudo-label outputs")
            return
    command = [
        sys.executable, str(ROOT / "scripts" / "run_official_yolact_video.py"),
        "--repo", str(ROOT),
        "--checkpoint", str(parameters["checkpoint"]),
        "--video", str(camera["video"]),
        "--output-dir", str(stage_root),
        "--start-frame", str(start),
        "--frame-count", str(count),
        "--animal-count", str(config.raw["dataset"]["animal_count"]),
        "--threshold", str(parameters["threshold"]),
        "--device", device,
    ]
    started = time.time()
    run_command(command, stage_root / "logs" / "yolact_pseudo.log")
    summary = checked_summary(summary_path, expected)
    checked_output_files(stage_root, summary)
    atomic_json(status_path, {"success": True, "started_at": started,
                              "finished_at": time.time(), "summary": str(summary_path)})


def run_yolact_dataset(config: PipelineConfig, resume: bool) -> None:
    camera, start, count = training_source(config)
    parameters = config.raw["training"]["yolact"]
    stage_root = config.output_dir / "training" / "yolact_dataset"
    status_path = stage_root / "status.json"
    summary_path = stage_root / "dataset_summary.json"
    expected = {"success": True, "frame_count": count,
                "animal_count": config.raw["dataset"]["animal_count"]}
    if resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("success") is True:
            summary = checked_summary(summary_path, expected)
            checked_output_files(stage_root, summary)
            print("resume: validated YOLACT training dataset")
            return
    labels = parameters.get("labels_json")
    mask_start = start
    if labels:
        labels = Path(labels)
        mask_start = int(parameters.get("labels_mask_start_frame", start))
    else:
        labels = config.output_dir / "training" / "yolact_pseudo" / "all_self_mask.json"
        mask_start = 0
    if not labels.is_file():
        raise RuntimeError(f"YOLACT dataset requires reviewed/pseudo labels: {labels}")
    command = [
        sys.executable, str(ROOT / "scripts" / "build_yolact_dataset.py"),
        "--video", str(camera["video"]), "--segmentation-json", str(labels),
        "--output-dir", str(stage_root), "--start-frame", str(start),
        "--mask-start-frame", str(mask_start), "--frame-count", str(count),
        "--training-fraction", str(parameters.get("training_fraction", 0.8)),
    ]
    started = time.time()
    run_command(command, stage_root / "logs" / "yolact_dataset.log")
    summary = checked_summary(summary_path, expected)
    checked_output_files(stage_root, summary)
    if int(summary.get("train_images", 0)) < 1 or int(summary.get("valid_images", 0)) < 1:
        raise RuntimeError("YOLACT dataset has an empty train or valid split")
    atomic_json(status_path, {"success": True, "started_at": started,
                              "finished_at": time.time(), "summary": str(summary_path)})


def run_yolact_train(config: PipelineConfig, device: str, resume: bool) -> None:
    parameters = config.raw["training"]["yolact"]
    stage_root = config.output_dir / "training" / "yolact_model"
    status_path = stage_root / "status.json"
    summary_path = stage_root / "training_summary.json"
    if resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("success") is True:
            summary = checked_summary(summary_path, {"success": True})
            checked_output_files(stage_root, summary)
            print("resume: validated YOLACT training outputs")
            return
    command = [
        sys.executable, str(ROOT / "scripts" / "train_yolact.py"),
        "--dataset-root", str(config.output_dir / "training" / "yolact_dataset"),
        "--output-dir", str(stage_root), "--device", device,
        "--iterations", str(parameters.get("iterations", 1)),
        "--batch-size", str(parameters.get("batch_size", 2)),
        "--workers", str(parameters.get("workers", 0)),
        "--learning-rate", str(parameters.get("learning_rate", 1e-4)),
        "--momentum", str(parameters.get("momentum", 0.9)),
        "--weight-decay", str(parameters.get("weight_decay", 5e-4)),
        "--random-seed", str(parameters.get("random_seed", 42)),
    ]
    if parameters.get("training_initial_checkpoint"):
        command += ["--initial-checkpoint", str(parameters["training_initial_checkpoint"])]
    elif parameters.get("training_resume_checkpoint"):
        command += ["--resume-checkpoint", str(parameters["training_resume_checkpoint"])]
    else:
        command += ["--initial-checkpoint", str(parameters["checkpoint"])]
    started = time.time()
    run_command(command, stage_root / "logs" / "yolact_train.log")
    summary = checked_summary(summary_path, {"success": True})
    checked_output_files(stage_root, summary)
    history = summary.get("history", [])
    if not history or not all(np_is_finite_number(item.get("total_loss")) for item in history):
        raise RuntimeError("YOLACT training did not report finite losses")
    atomic_json(status_path, {"success": True, "started_at": started,
                              "finished_at": time.time(), "summary": str(summary_path)})


def run_coca_dataset(config: PipelineConfig, resume: bool) -> None:
    camera, start, count = training_source(config)
    parameters = config.raw["training"]["coca"]
    clip_length = int(parameters.get("clip_length", count))
    clip_count = int(parameters.get("clip_count", 1))
    clip_stride = int(parameters.get("clip_stride", clip_length))
    stage_root = config.output_dir / "training" / "coca_dataset"
    status_path = stage_root / "status.json"
    summary_path = stage_root / "coca_summary.json"
    expected = {"success": True, "frame_count": clip_length,
                "animal_count": config.raw["dataset"]["animal_count"]}
    if "clip_count" in parameters:
        expected["clip_count"] = clip_count
    if resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("success") is True:
            summary = checked_summary(summary_path, expected)
            checked_output_files(stage_root, summary)
            print("resume: validated COCA dataset outputs")
            return
    segmentation_value = parameters.get("segmentation_json")
    segmentation = (
        Path(segmentation_value) if segmentation_value
        else config.output_dir / "training" / "yolact_pseudo" / "all_self_mask.json"
    )
    mask_start = (
        int(parameters.get("mask_start_frame", start)) if segmentation_value else 0
    )
    if not segmentation.is_file():
        raise RuntimeError(f"COCA requires YOLACT pseudo-label output: {segmentation}")
    command = [
        sys.executable, str(ROOT / "scripts" / "generate_coca_vis_dataset.py"),
        "--video", str(camera["video"]),
        "--segmentation-json", str(segmentation),
        "--output-dir", str(stage_root),
        "--start-frame", str(start),
        "--mask-start-frame", str(mask_start),
        "--frame-count", str(clip_length),
        "--clip-count", str(clip_count),
        "--clip-stride", str(clip_stride),
        "--validation-fraction", str(parameters.get("validation_fraction", 0.1)),
        "--test-fraction", str(parameters.get("test_fraction", 0.1)),
        "--random-seed", str(parameters.get("random_seed", 42)),
        "--category-name", str(parameters["category_name"]),
    ]
    started = time.time()
    run_command(command, stage_root / "logs" / "coca_dataset.log")
    summary = checked_summary(summary_path, expected)
    checked_output_files(stage_root, summary)
    if int(summary.get("overlap_frame_count", 0)) < 1:
        raise RuntimeError("COCA dataset contains no synthetic occlusion frames")
    if clip_count > 1 and summary.get("split_source_overlap") is not False:
        raise RuntimeError("Formal multi-clip COCA dataset has overlapping source splits")
    atomic_json(status_path, {"success": True, "started_at": started,
                              "finished_at": time.time(), "summary": str(summary_path)})


def run_vistr_train(config: PipelineConfig, device: str, resume: bool) -> None:
    parameters = config.raw["training"]["vistr"]
    stage_root = config.output_dir / "training" / "vistr_model"
    status_path = stage_root / "status.json"
    summary_path = stage_root / "training_summary.json"
    if resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("success") is True:
            summary = checked_summary(summary_path, {"success": True})
            checked_output_files(stage_root, summary)
            print("resume: validated VisTR training outputs")
            return
    command = [
        sys.executable, str(ROOT / "scripts" / "train_vistr.py"),
        "--dataset-root", str(config.output_dir / "training" / "coca_dataset"),
        "--output-dir", str(stage_root),
        "--device", device,
        "--epochs", str(parameters["epochs"]),
        "--batch-size", str(parameters["batch_size"]),
        "--workers", str(parameters["workers"]),
        "--random-seed", str(parameters.get("random_seed", 42)),
    ]
    if parameters.get("initial_checkpoint"):
        command += ["--initial-checkpoint", str(parameters["initial_checkpoint"])]
    else:
        command += ["--resume-checkpoint", str(parameters["resume_checkpoint"])]
    if parameters.get("maximum_samples") is not None:
        command += ["--maximum-samples", str(parameters["maximum_samples"])]
    started = time.time()
    run_command(command, stage_root / "logs" / "vistr_train.log")
    summary = checked_summary(summary_path, {"success": True})
    checked_output_files(stage_root, summary)
    history = summary.get("history", [])
    if not history or not all(np_is_finite_number(item.get("loss")) for item in history):
        raise RuntimeError("VisTR training did not report finite loss history")
    atomic_json(status_path, {"success": True, "started_at": started,
                              "finished_at": time.time(), "summary": str(summary_path)})


def np_is_finite_number(value: Any) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return number == number and number not in (float("inf"), float("-inf"))


def run_reid_manifest(config: PipelineConfig, resume: bool) -> None:
    parameters = config.raw["training"]["reid"]
    stage_root = config.output_dir / "training" / "reid_manifest"
    status_path = stage_root / "status.json"
    manifest_path = stage_root / "manifest.csv"
    if resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("success") is True:
            if not manifest_path.is_file() or manifest_path.stat().st_size == 0:
                raise RuntimeError(f"Missing ReID manifest: {manifest_path}")
            print("resume: validated ReID manifest")
            return
    command = [sys.executable, str(ROOT / "scripts" / "build_reid_manifest.py")]
    for source in parameters["source_roots"]:
        command += ["--source-root", str(source)]
    command += ["--output", str(manifest_path)]
    started = time.time()
    run_command(command, stage_root / "logs" / "reid_manifest.log")
    if not manifest_path.is_file() or manifest_path.stat().st_size == 0:
        raise RuntimeError("ReID manifest builder did not write a non-empty CSV")
    rows = list(csv.DictReader(manifest_path.open(encoding="utf-8")))
    classes = sorted({row["label"] for row in rows})
    if len(classes) < 2 or any(
        not any(row["label"] == label and row["split"] == split for row in rows)
        for label in classes for split in ("train", "val")
    ):
        raise RuntimeError("ReID manifest lacks at least two complete train/val identities")
    atomic_json(status_path, {"success": True, "started_at": started,
                              "finished_at": time.time(), "row_count": len(rows),
                              "class_names": classes})


def run_reid_train(config: PipelineConfig, device: str, resume: bool) -> None:
    parameters = config.raw["training"]["reid"]
    stage_root = config.output_dir / "training" / "reid_model"
    status_path = stage_root / "status.json"
    summary_path = stage_root / "training_summary.json"
    if resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("success") is True:
            summary = checked_summary(summary_path, {"success": True})
            checked_output_files(stage_root, summary)
            print("resume: validated ReID training outputs")
            return
    manifest = config.output_dir / "training" / "reid_manifest" / "manifest.csv"
    if not manifest.is_file():
        raise RuntimeError(f"ReID training requires manifest: {manifest}")
    command = [
        sys.executable, str(ROOT / "scripts" / "train_reid.py"),
        "--manifest", str(manifest), "--output-dir", str(stage_root),
        "--device", device, "--epochs", str(parameters["epochs"]),
        "--batch-size", str(parameters["batch_size"]),
        "--workers", str(parameters["workers"]),
        "--learning-rate", str(parameters.get("learning_rate", 1e-4)),
        "--weight-decay", str(parameters.get("weight_decay", 1e-5)),
        "--random-seed", str(parameters.get("random_seed", 1234)),
    ]
    if parameters.get("initial_checkpoint"):
        command += ["--initial-checkpoint", str(parameters["initial_checkpoint"])]
    else:
        command += ["--resume-checkpoint", str(parameters["resume_checkpoint"])]
    if bool(parameters.get("freeze_backbone", False)):
        command.append("--freeze-backbone")
    started = time.time()
    run_command(command, stage_root / "logs" / "reid_train.log")
    summary = checked_summary(summary_path, {"success": True})
    checked_output_files(stage_root, summary)
    final_metrics = summary.get("final_metrics", {})
    if not all(np_is_finite_number(final_metrics.get(key)) for key in
               ("train_loss", "train_accuracy", "val_loss", "val_accuracy")):
        raise RuntimeError("ReID training did not report finite final metrics")
    atomic_json(status_path, {"success": True, "started_at": started,
                              "finished_at": time.time(), "summary": str(summary_path)})


def run_dlc_dataset(config: PipelineConfig, resume: bool) -> None:
    camera, start, count = training_source(config)
    parameters = config.raw["training"]["dlc"]
    stage_root = config.output_dir / "training" / "dlc_project"
    status_path = stage_root / "status.json"
    if resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        summary_path = Path(status.get("summary", ""))
        dlc_config = Path(status.get("dlc_config", ""))
        if status.get("success") is True and summary_path.is_file() and dlc_config.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if int(summary.get("training_image_count", 0)) < 1:
                raise RuntimeError("DLC project summary has no training images")
            print("resume: validated DLC training dataset")
            return
    command = [
        sys.executable, str(ROOT / "scripts" / "build_dlc_training_project.py"),
        "--video", str(camera["video"]), "--pose-npz", str(parameters["pose_npz"]),
        "--output-dir", str(stage_root), "--project-name", str(parameters["project_name"]),
        "--scorer", str(parameters["scorer"]), "--start-frame", str(start),
        "--maximum-frames", str(count), "--crop-size", str(parameters["crop_size"]),
        "--training-fraction", str(parameters["training_fraction"]),
        "--create-training-dataset",
    ]
    started = time.time()
    run_command(command, stage_root / "logs" / "dlc_dataset.log")
    summaries = list(stage_root.glob("*/sbea_training_project_summary.json"))
    configs = list(stage_root.glob("*/config.yaml"))
    if len(summaries) != 1 or len(configs) != 1:
        raise RuntimeError(f"Expected one DLC project summary/config, got {summaries}, {configs}")
    summary = json.loads(summaries[0].read_text(encoding="utf-8"))
    expected_images = count * config.raw["dataset"]["animal_count"]
    if summary.get("training_image_count") != expected_images:
        raise RuntimeError(
            f"DLC training image count {summary.get('training_image_count')} != {expected_images}"
        )
    atomic_json(status_path, {"success": True, "started_at": started,
                              "finished_at": time.time(), "summary": str(summaries[0]),
                              "dlc_config": str(configs[0])})


def run_dlc_train(config: PipelineConfig, device: str, resume: bool) -> None:
    if not device.startswith("cuda:"):
        raise ConfigurationError("DLC training stage requires cuda:N")
    parameters = config.raw["training"]["dlc"]
    dataset_status_path = config.output_dir / "training" / "dlc_project" / "status.json"
    if not dataset_status_path.is_file():
        raise RuntimeError("DLC training requires completed dlc_dataset stage")
    dataset_status = json.loads(dataset_status_path.read_text(encoding="utf-8"))
    dlc_config = Path(dataset_status["dlc_config"])
    stage_root = config.output_dir / "training" / "dlc_model"
    status_path = stage_root / "status.json"
    if resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        summary_path = Path(status.get("summary", ""))
        if status.get("success") is True and summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if not summary.get("success") or not all(
                Path(prefix + ".index").is_file() for prefix in summary.get("snapshots", [])
            ):
                raise RuntimeError("DLC training summary/snapshots are incomplete")
            print("resume: validated DLC training outputs")
            return
    command = [
        sys.executable, str(ROOT / "scripts" / "train_dlc.py"),
        "--config", str(dlc_config), "--max-iterations", str(parameters["max_iterations"]),
        "--display-iterations", str(parameters["display_iterations"]),
        "--save-iterations", str(parameters["save_iterations"]),
        "--gpu", device.split(":", 1)[1],
    ]
    if parameters.get("initial_checkpoint_prefix"):
        command += ["--initial-checkpoint-prefix", str(parameters["initial_checkpoint_prefix"])]
    else:
        command += ["--resume-checkpoint-prefix", str(parameters["resume_checkpoint_prefix"])]
    environment = os.environ.copy()
    library_dirs = [Path(sys.prefix) / "lib", Path(sys.prefix) / "lib" /
                    f"python{sys.version_info.major}.{sys.version_info.minor}" /
                    "site-packages" / "torch" / "lib"]
    existing = environment.get("LD_LIBRARY_PATH")
    environment["LD_LIBRARY_PATH"] = os.pathsep.join(
        [str(path) for path in library_dirs if path.is_dir()] + ([existing] if existing else [])
    )
    environment["CUDA_VISIBLE_DEVICES"] = device.split(":", 1)[1]
    started = time.time()
    run_command(command, stage_root / "logs" / "dlc_train.log", environment)
    summary_path = dlc_config.parent / "sbea_dlc_training_summary.json"
    if not summary_path.is_file():
        raise RuntimeError("DLC trainer did not write its summary")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not summary.get("success") or not summary.get("snapshots"):
        raise RuntimeError("DLC training returned no successful snapshots")
    for prefix in summary["snapshots"]:
        if not Path(prefix + ".index").is_file():
            raise RuntimeError(f"Missing DLC snapshot index: {prefix}.index")
    atomic_json(status_path, {"success": True, "started_at": started,
                              "finished_at": time.time(), "summary": str(summary_path),
                              "latest_snapshot": summary["latest_snapshot"]})


def main() -> int:
    args = parse_args()
    try:
        if args.skip_input_existence_check and not args.validate_only:
            raise ConfigurationError(
                "--skip-input-existence-check is only allowed with --validate-only"
            )
        config = load_config(args.config, check_inputs=not args.skip_input_existence_check)
        device = args.device or config.raw.get("inference", {}).get("device", "cuda:0")
        if not (device == "cpu" or device.startswith("cuda:")):
            raise ConfigurationError(f"Unsupported device: {device}")
        config_fingerprint = configuration_fingerprint(config, device)
        input_fingerprints = (
            {}
            if args.skip_input_existence_check
            else external_input_fingerprints(config)
        )
        input_fingerprint = external_input_fingerprint_sha256(input_fingerprints)
        manifest = {
            "schema_version": 3,
            "config": str(config.path),
            "config_fingerprint_sha256": config_fingerprint,
            "external_input_fingerprint_sha256": input_fingerprint,
            "external_input_fingerprints": input_fingerprints,
            "project": config.raw["project"]["name"],
            "device": device,
            "camera_count": len(config.cameras),
            "animal_count": config.raw["dataset"]["animal_count"],
            "keypoint_count": len(config.keypoints),
            "fps": config.raw["dataset"]["fps"],
            "validated_at": time.time(),
        }
        if not args.validate_only:
            config.output_dir.mkdir(parents=True, exist_ok=True)
            manifest_path = config.output_dir / "manifest.json"
            resume = bool(config.raw["project"].get("resume", True))
            if resume and manifest_path.is_file():
                previous = json.loads(manifest_path.read_text(encoding="utf-8"))
                if previous.get("config_fingerprint_sha256") != config_fingerprint:
                    raise ConfigurationError(
                        "Refusing to resume outputs produced by a different or legacy config; "
                        "use a new project.output_dir"
                    )
                if input_fingerprints:
                    if (
                        previous.get("schema_version", 0) < 3
                        or "external_input_fingerprint_sha256" not in previous
                    ):
                        raise ConfigurationError(
                            "Refusing to resume external inputs with a legacy manifest; "
                            "independently verify the outputs, then migrate the manifest"
                        )
                    if previous.get(
                        "external_input_fingerprint_sha256"
                    ) != input_fingerprint:
                        raise ConfigurationError(
                            "Refusing to resume because external input content changed at "
                            "the configured path; use a new project.output_dir"
                        )
            atomic_json(manifest_path, manifest)
        print(json.dumps(manifest, ensure_ascii=False))
        if args.validate_only:
            return 0
        stages = (
            [value.strip() for value in args.stages.split(",") if value.strip()]
            if args.stages
            else config.raw.get("pipeline", {}).get("stages", ["segmentation", "pose2d"])
        )
        unknown = set(stages) - {
            "yolact_pseudo", "yolact_dataset", "yolact_train", "coca_dataset",
            "vistr_train", "reid_manifest", "reid_train",
            "dlc_dataset", "dlc_train",
            "preflight", "sync_check",
            "segmentation", "pose2d", "reconstruction", "identity", "quality_report",
            "social_features",
            "behavior_l1", "behavior_l2_init", "behavior_l2_aca", "behavior_map",
        }
        if unknown:
            raise ConfigurationError(f"Stages not migrated in unified runner yet: {sorted(unknown)}")
        resume = bool(config.raw["project"].get("resume", True))
        if "preflight" in stages:
            run_preflight(config, resume)
        if "sync_check" in stages:
            run_sync_check(config, resume)
        if "yolact_pseudo" in stages:
            run_yolact_pseudo(config, device, resume)
        if "yolact_dataset" in stages:
            run_yolact_dataset(config, resume)
        if "yolact_train" in stages:
            run_yolact_train(config, device, resume)
        if "coca_dataset" in stages:
            run_coca_dataset(config, resume)
        if "vistr_train" in stages:
            run_vistr_train(config, device, resume)
        if "reid_manifest" in stages:
            run_reid_manifest(config, resume)
        if "reid_train" in stages:
            run_reid_train(config, device, resume)
        if "dlc_dataset" in stages:
            run_dlc_dataset(config, resume)
        if "dlc_train" in stages:
            run_dlc_train(config, device, resume)
        if "segmentation" in stages:
            run_segmentation(config, device, resume)
        if "pose2d" in stages:
            run_pose2d(config, device, resume)
        if "reconstruction" in stages:
            run_reconstruction(config, resume)
        if "identity" in stages:
            run_identity(config, device, resume)
        if "quality_report" in stages:
            run_quality_report(config, resume)
        if "social_features" in stages:
            run_social_features(config, resume)
        if "behavior_l1" in stages:
            run_behavior_l1(config, resume)
        if "behavior_l2_init" in stages:
            run_behavior_l2_init(config, resume)
        if "behavior_l2_aca" in stages:
            run_behavior_l2_aca(config, device, resume)
        if "behavior_map" in stages:
            run_behavior_map(config, resume)
        return 0
    except (ConfigurationError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"pipeline failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
