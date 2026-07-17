"""YOLACT++、COCA、VisTR、DeepLabCut和ReID训练编排阶段。"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from sbea_linux.config import ConfigurationError, PipelineConfig
from sbea_linux.pipeline.runtime import (
    PROJECT_ROOT as ROOT,
    atomic_json,
    checked_output_files,
    checked_summary,
    run_command,
)

def training_source(config: PipelineConfig) -> tuple[dict[str, Any], int, int]:
    """解析训练源相机和同步后的半开帧区间。"""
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
    """用官方 YOLACT++ GPU 推理生成可人工修正的连续 RLE 伪标签。"""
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
    """把 reviewed/伪 RLE 转成 YOLACT++ COCO 训练与验证数据集。"""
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
    """保持官方网络和分类头契约，在 GPU 上训练或恢复 YOLACT++。"""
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
    """构造连续遮挡复制粘贴数据，并按源 clip 隔离 train/valid/test。"""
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
    """复用发布版 VisTR 模型、损失和 engine 在 GPU 上训练/恢复。"""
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
    """验证训练摘要数值，拒绝 NaN/Inf 被 JSON 当作正常指标。"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return number == number and number not in (float("inf"), float("-inf"))


def run_reid_manifest(config: PipelineConfig, resume: bool) -> None:
    """固定 ReID 训练/验证图片清单，并检查每个 split 覆盖全部身份。"""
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
    """训练 EfficientNet-B4 身份分类器并保存可恢复状态和纯模型权重。"""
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
    """由姿态初值和 crop 创建标准 DLC 工程，供人工修正关键点。"""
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
    """使用官方 DLC/ResNet-50 图和 GPU 训练，严格检查新 snapshot 完整性。"""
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
