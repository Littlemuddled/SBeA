"""数据预检、同步、视觉推理、3D重建、身份和质量门禁阶段。"""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path
from sbea.config import ConfigurationError, PipelineConfig
from sbea.pipeline.runtime import (
    PROJECT_ROOT as ROOT,
    atomic_json,
    camera_start_frame,
    checked_output_files,
    checked_summary,
    configured_input_path,
    requested_frame_count,
    run_command,
)


def _same_file_content(left: Path, right: Path) -> bool:
    """逐块比较文件，避免filecmp缓存漏掉同尺寸、同mtime的原地改写。"""

    if left.stat().st_size != right.stat().st_size:
        return False
    with left.open("rb") as left_handle, right.open("rb") as right_handle:
        while True:
            left_block = left_handle.read(4 * 1024 * 1024)
            right_block = right_handle.read(4 * 1024 * 1024)
            if left_block != right_block:
                return False
            if not left_block:
                return True


def _ensure_identity_artifact_alias(source: Path, alias: Path, description: str) -> None:
    """原子物化身份产物别名；已存在时只接受逐字节相同的文件。"""

    if not source.is_file() or source.stat().st_size == 0:
        raise RuntimeError(f"Missing identity {description} source: {source}")
    if alias.is_file():
        if alias.stat().st_size == 0 or not _same_file_content(source, alias):
            raise RuntimeError(
                f"Standard and compatibility identity {description} files differ: "
                f"{alias} != {source}"
            )
        return
    temporary = alias.with_suffix(alias.suffix + ".tmp")
    shutil.copy2(source, temporary)
    os.replace(temporary, alias)
    if not _same_file_content(source, alias):
        raise RuntimeError(f"Identity {description} atomic copy verification failed: {alias}")


def _ensure_standard_identity_npz(model_id3d: Path, standard_id3d: Path) -> None:
    """原子生成最终带身份3D标准名，并拒绝同名文件指向不同数值产物。"""

    _ensure_identity_artifact_alias(model_id3d, standard_id3d, "NPZ")


def _ensure_identity_csv_aliases(stage_root: Path, output_stem: str) -> list[str]:
    """补齐带实验前缀的身份 CSV，同时保留无前缀通用文件名。"""

    aliases = []
    for compatibility_name in ("predid.csv", "corrpredid.csv"):
        alias = stage_root / f"{output_stem}-{compatibility_name}"
        _ensure_identity_artifact_alias(
            stage_root / compatibility_name, alias, "CSV"
        )
        aliases.append(alias.name)
    return aliases

def run_preflight(config: PipelineConfig, resume: bool) -> None:
    """解码各路视频并验证帧范围、分辨率、FPS和标定几何。"""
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
        sys.executable, "-m", "sbea.data.preflight",
        "--config", str(config.path), "--output-dir", str(stage_root),
    ]
    started = time.time()
    run_command(command, stage_root / "logs" / "preflight.log")
    summary = checked_summary(summary_path, expected)
    checked_output_files(stage_root, summary)
    atomic_json(status_path, {"success": True, "started_at": started,
                              "finished_at": time.time(), "summary": str(summary_path)})


def run_sync_check(config: PipelineConfig, resume: bool) -> None:
    """比较多视角运动信号的时延相关，只诊断而不静默改写同步偏移。"""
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
        sys.executable, "-m", "sbea.multiview.synchronization",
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


def run_segmentation(config: PipelineConfig, device: str, resume: bool) -> None:
    """逐相机运行 VisTR，保留原始/校正 RLE 和时序跟踪诊断。"""
    stage_root = config.output_dir / "stages" / "segmentation"
    status_path = stage_root / "status.json"
    external_root = config.raw.get("inputs", {}).get("segmentation_root")
    if external_root:
        external_root = Path(external_root)
        stage_root.mkdir(parents=True, exist_ok=True)
        summaries = []
        for camera in config.cameras:
            stem = Path(camera["video"]).stem
            source_dir = external_root / camera["name"]
            source_json = source_dir / f"{stem}-correctedresult.json"
            if not source_json.is_file() or source_json.stat().st_size == 0:
                raise RuntimeError(f"Missing external segmentation input: {source_json}")
            target_dir = stage_root / camera["name"]
            target_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_json, target_dir / source_json.name)
            payload = json.loads(source_json.read_text(encoding="utf-8"))
            frame_count = len(payload.get("annotations", [{}])[0].get("segmentations", []))
            summary = {
                "success": True,
                "external_input": True,
                "source": str(source_json),
                "frame_count": frame_count,
                "instance_count": int(config.raw["dataset"]["animal_count"]),
                "output_files": [source_json.name],
            }
            summary_path = target_dir / f"{stem}-vistr-summary.json"
            summary_path.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            summaries.append(summary)
        atomic_json(
            status_path,
            {
                "success": True,
                "external_input": True,
                "source_root": str(external_root),
                "camera_count": len(summaries),
                "started_at": time.time(),
                "finished_at": time.time(),
            },
        )
        return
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
            "-m", "sbea.segmentation.vistr",
            "--checkpoint", str(checkpoint),
            "--video", str(camera["video"]),
            "--output-dir", str(output),
            "--device", device,
            "--expected-instance-count", str(config.raw["dataset"]["animal_count"]),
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
    """按实例掩码裁剪目标并在 GPU 上运行 DeepLabCut 关键点模型。"""
    stage_root = config.output_dir / "stages" / "pose2d"
    segmentation_root = configured_input_path(
        config, "segmentation_root", config.output_dir / "stages" / "segmentation"
    )
    status_path = stage_root / "status.json"
    maximum = requested_frame_count(config)
    expected = {"instance_count": config.raw["dataset"]["animal_count"],
                "keypoint_count": len(config.keypoints)}
    external_root = config.raw.get("inputs", {}).get("pose_root")
    if external_root:
        external_root = Path(external_root)
        stage_root.mkdir(parents=True, exist_ok=True)
        for camera in config.cameras:
            source_dir = external_root / camera["name"]
            source_npz = source_dir / "dlc_video_poses.npz"
            source_summary = source_dir / "dlc_video_summary.json"
            if not source_npz.is_file() or source_npz.stat().st_size == 0:
                raise RuntimeError(f"Missing external pose input: {source_npz}")
            if not source_summary.is_file() or source_summary.stat().st_size == 0:
                raise RuntimeError(f"Missing external pose summary: {source_summary}")
            target_dir = stage_root / camera["name"]
            target_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_npz, target_dir / source_npz.name)
            shutil.copy2(source_summary, target_dir / source_summary.name)
        atomic_json(
            status_path,
            {
                "success": True,
                "external_input": True,
                "source_root": str(external_root),
                "camera_count": len(config.cameras),
                "started_at": time.time(),
                "finished_at": time.time(),
            },
        )
        return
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
            "-m", "sbea.pose.inference",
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
    """跨视角匹配、三角化、地面旋转并写入 NPZ 三维结果。

    identity.source=model 时这里只写临时轨迹列标签；真正的动物身份由后续
    identity 阶段根据 EfficientNet 概率和时序连续性写入 model-id3d.npz。
    """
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
        identity_note = "Provided corrected identity reference"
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
        "-m", "sbea.reconstruction.pipeline",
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
    reference_id3d = identity.get("reference_id3d")
    if reference_id3d:
        command += ["--reference-id3d", str(reference_id3d)]
    started = time.time()
    run_command(command, stage_root / "logs" / "reconstruction.log")
    summary = checked_summary(summary_path, expected)
    if summary.get("nan_count") != 0:
        raise RuntimeError(f"Reconstruction contains NaN: {summary.get('nan_count')}")
    atomic_json(status_path, {"success": True, "started_at": started, "finished_at": time.time(),
                              "summary": str(summary_path), "pose_root": str(pose_root)})


def run_identity(config: PipelineConfig, device: str, resume: bool) -> None:
    """运行多视角 EfficientNet-B4 ReID，并将身份连续性修正应用到3D轨迹。"""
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
    stem = str(config.raw["dataset"].get("output_stem", config.raw["project"]["name"]))
    model_output_stem = f"{stem}-model"
    model_id3d = stage_root / f"{model_output_stem}-id3d.npz"
    standard_id3d = stage_root / f"{stem}-id3d.npz"
    if resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("success") is True:
            summary = checked_summary(summary_path, expected)
            checked_output_files(stage_root, summary)
            _ensure_standard_identity_npz(model_id3d, standard_id3d)
            csv_aliases = _ensure_identity_csv_aliases(stage_root, model_output_stem)
            outputs = list(summary.get("output_files", []))
            missing_aliases = [
                name for name in [standard_id3d.name, *csv_aliases] if name not in outputs
            ]
            if missing_aliases:
                outputs.extend(missing_aliases)
                summary["output_files"] = outputs
                summary["standard_identity_npz"] = standard_id3d.name
                summary["prefixed_identity_csvs"] = csv_aliases
                atomic_json(summary_path, summary)
            print("resume: validated identity outputs")
            return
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
        "-m", "sbea.identity.inference",
        "--videos", *videos,
        "--segmentations", *segmentations,
        "--reconstruction-npz", str(reconstruction_npz),
        "--checkpoint", str(config.raw["models"]["identity"]["checkpoint"]),
        "--animal-ids", ",".join(map(str, config.raw["dataset"]["animal_ids"])),
        "--class-names", ",".join(map(str, identity["class_names"])),
        "--identity-correction", str(identity.get("correction", "forward_fill")),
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
        "--output-stem", model_output_stem,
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
    _ensure_standard_identity_npz(model_id3d, standard_id3d)
    csv_aliases = _ensure_identity_csv_aliases(stage_root, model_output_stem)
    outputs = list(summary.get("output_files", []))
    for name in [standard_id3d.name, *csv_aliases]:
        if name not in outputs:
            outputs.append(name)
    summary["output_files"] = outputs
    summary["standard_identity_npz"] = standard_id3d.name
    summary["prefixed_identity_csvs"] = csv_aliases
    atomic_json(summary_path, summary)
    checked_output_files(stage_root, summary)
    atomic_json(
        status_path,
        {"success": True, "started_at": started, "finished_at": time.time(),
         "summary": str(summary_path), "model_id3d": str(model_id3d),
         "standard_id3d": str(standard_id3d),
         "segmentation_root": str(segmentation_root),
         "reconstruction_npz": str(reconstruction_npz)},
    )


def run_quality_report(config: PipelineConfig, resume: bool) -> None:
    """独立重读2D/3D/身份结果，执行数值门禁并生成最差帧重投影诊断。"""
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
    pose_root = Path(
        settings.get(
            "pose_root",
            configured_input_path(config, "pose_root", config.output_dir / "stages" / "pose2d"),
        )
    )
    if not reconstruction.is_file():
        raise RuntimeError(f"Missing reconstruction for quality report: {reconstruction}")
    command = [
        sys.executable, "-m", "sbea.evaluation.quality_report",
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
