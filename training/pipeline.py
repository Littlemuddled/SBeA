"""YOLACT++、COCA、VisTR、DeepLabCut和ReID训练编排阶段。"""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import cv2

from sbea.config import ConfigurationError, PipelineConfig
from sbea.pipeline.runtime import (
    PROJECT_ROOT as ROOT,
    atomic_json,
    checked_output_files,
    checked_summary,
    run_command,
)
from training.model_delivery import validate_model_manifest, write_model_manifest


def _deliver_model(
    config: PipelineConfig,
    model_type: str,
    stage_root: Path,
    summary: dict[str, Any],
) -> Path:
    """生成并立即复核模型清单，确保训练与推理交接文件完整。"""

    manifest_path = write_model_manifest(
        config=config,
        model_type=model_type,
        stage_root=stage_root,
        summary=summary,
    )
    validate_model_manifest(manifest_path, verify_hashes=True)
    return manifest_path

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
    """用 YOLACT++ GPU 推理生成可人工修正的连续 RLE 伪标签。"""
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
        sys.executable, "-m", "sbea.segmentation.yolact",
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
        sys.executable, "-m", "training.datasets.yolact",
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
            _deliver_model(config, "yolact", stage_root, summary)
            print("resume: validated YOLACT training outputs")
            return
    command = [
        sys.executable, "-m", "training.segmentation.train_yolact",
        "--dataset-root", str(
            parameters.get("dataset_root")
            or config.output_dir / "training" / "yolact_dataset"
        ),
        "--output-dir", str(stage_root), "--device", device,
        "--iterations", str(parameters.get("iterations", 1)),
        "--save-interval", str(parameters.get("save_interval", 1000)),
        "--print-interval", str(parameters.get("print_interval", 20)),
        "--batch-size", str(parameters.get("batch_size", 2)),
        "--workers", str(parameters.get("workers", 0)),
        "--learning-rate", str(parameters.get("learning_rate", 1e-4)),
        "--momentum", str(parameters.get("momentum", 0.9)),
        "--weight-decay", str(parameters.get("weight_decay", 5e-4)),
        "--random-seed", str(parameters.get("random_seed", 42)),
    ]
    internal_resume = stage_root / "last_training_checkpoint.pth"
    if resume and internal_resume.is_file():
        command += ["--resume-checkpoint", str(internal_resume)]
    elif parameters.get("training_initial_checkpoint"):
        command += ["--initial-checkpoint", str(parameters["training_initial_checkpoint"])]
    elif parameters.get("training_resume_checkpoint"):
        command += ["--resume-checkpoint", str(parameters["training_resume_checkpoint"])]
    else:
        # 配置校验已确保这是显式选择，不能把伪标签教师权重偷偷当训练初值。
        command.append("--random-initialization")
        if parameters.get("backbone_checkpoint"):
            command += ["--backbone-checkpoint", str(parameters["backbone_checkpoint"])]
    started = time.time()
    run_command(command, stage_root / "logs" / "yolact_train.log")
    summary = checked_summary(summary_path, {"success": True})
    checked_output_files(stage_root, summary)
    history = summary.get("history", [])
    if not history or not all(np_is_finite_number(item.get("total_loss")) for item in history):
        raise RuntimeError("YOLACT training did not report finite losses")
    manifest_path = _deliver_model(config, "yolact", stage_root, summary)
    atomic_json(status_path, {"success": True, "started_at": started,
                              "finished_at": time.time(), "summary": str(summary_path),
                              "model_manifest": str(manifest_path)})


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
    source_manifest_value = parameters.get("source_manifest")
    background_sample_count = int(parameters.get("background_sample_count", 120))
    minimum_visible_fraction = float(
        parameters.get(
            "minimum_visible_mask_fraction", 0.10 if source_manifest_value else 0.0
        )
    )
    maximum_trajectory_attempts = int(
        parameters.get("maximum_trajectory_attempts", 16)
    )
    expected = {
        "success": True,
        "animal_count": config.raw["dataset"]["animal_count"],
        "source_mode": "session_manifest" if source_manifest_value else "single_video",
    }
    if source_manifest_value:
        expected.update(
            {
                "background_mode": "source_session_sampled_masked_median",
                "background_sample_count_requested": background_sample_count,
                "minimum_visible_mask_fraction_configured": minimum_visible_fraction,
            }
        )
    if not source_manifest_value:
        expected["frame_count"] = clip_length
        if "clip_count" in parameters:
            expected["clip_count"] = clip_count
    if resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("success") is True:
            summary = checked_summary(summary_path, expected)
            checked_output_files(stage_root, summary)
            print("resume: validated COCA dataset outputs")
            return
    command = [
        sys.executable, "-m", "training.datasets.coca",
        "--output-dir", str(stage_root),
        "--random-seed", str(parameters.get("random_seed", 42)),
        "--category-name", str(parameters["category_name"]),
        "--target-animal-count", str(config.raw["dataset"]["animal_count"]),
        "--background-sample-count", str(background_sample_count),
        "--minimum-visible-mask-fraction", str(minimum_visible_fraction),
        "--maximum-trajectory-attempts", str(maximum_trajectory_attempts),
    ]
    if source_manifest_value:
        command += ["--source-manifest", str(source_manifest_value)]
    else:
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
        command += [
            "--video", str(camera["video"]),
            "--segmentation-json", str(segmentation),
            "--start-frame", str(start),
            "--mask-start-frame", str(mask_start),
            "--frame-count", str(clip_length),
            "--clip-count", str(clip_count),
            "--clip-stride", str(clip_stride),
            "--validation-fraction", str(parameters.get("validation_fraction", 0.1)),
            "--test-fraction", str(parameters.get("test_fraction", 0.1)),
        ]
    started = time.time()
    run_command(command, stage_root / "logs" / "coca_dataset.log")
    summary = checked_summary(summary_path, expected)
    checked_output_files(stage_root, summary)
    if int(summary.get("overlap_frame_count", 0)) < 1:
        raise RuntimeError("COCA dataset contains no synthetic occlusion frames")
    if source_manifest_value:
        if summary.get("split_session_overlap") is not False:
            raise RuntimeError("Formal COCA dataset leaks a source session across splits")
        if summary.get("background_mode") != "source_session_sampled_masked_median":
            raise RuntimeError("Formal COCA dataset did not use complete-source backgrounds")
        backgrounds = summary.get("source_backgrounds")
        if not isinstance(backgrounds, list) or not backgrounds:
            raise RuntimeError("Formal COCA dataset did not retain source backgrounds")
        if float(summary.get("visible_to_full_ratio_min", -1.0)) < minimum_visible_fraction:
            raise RuntimeError("Formal COCA dataset violates minimum visible-mask fraction")
        montage = stage_root / "coca_source_backgrounds.jpg"
        if not montage.is_file() or cv2.imread(str(montage)) is None:
            raise RuntimeError("Formal COCA source-background montage is missing or invalid")
    elif clip_count > 1:
        raise RuntimeError(
            "A single continuous source video cannot be used as a formal multi-split COCA dataset"
        )
    atomic_json(status_path, {"success": True, "started_at": started,
                              "finished_at": time.time(), "summary": str(summary_path)})


def run_vistr_train(config: PipelineConfig, device: str, resume: bool) -> None:
    """使用工程内 VisTR 模型、损失和训练循环在 GPU 上训练或恢复。"""
    parameters = config.raw["training"]["vistr"]
    stage_root = config.output_dir / "training" / "vistr_model"
    status_path = stage_root / "status.json"
    summary_path = stage_root / "training_summary.json"
    if resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("success") is True:
            summary = checked_summary(summary_path, {"success": True})
            checked_output_files(stage_root, summary)
            _deliver_model(config, "vistr", stage_root, summary)
            print("resume: validated VisTR training outputs")
            return
    command = [
        sys.executable, "-m", "training.segmentation.train_vistr",
        "--dataset-root", str(
            parameters.get("dataset_root")
            or config.output_dir / "training" / "coca_dataset"
        ),
        "--output-dir", str(stage_root),
        "--device", device,
        "--epochs", str(parameters["epochs"]),
        "--batch-size", str(parameters["batch_size"]),
        "--workers", str(parameters["workers"]),
        "--random-seed", str(parameters.get("random_seed", 42)),
        "--instances-per-frame", str(config.raw["dataset"]["animal_count"]),
    ]
    # 显式透传两组学习率；省略字段时由 VisTR 训练入口使用其稳定默认值。
    if parameters.get("learning_rate") is not None:
        command += ["--learning-rate", str(parameters["learning_rate"])]
    if parameters.get("backbone_learning_rate") is not None:
        command += [
            "--backbone-learning-rate", str(parameters["backbone_learning_rate"])
        ]
    internal_resume = stage_root / "checkpoint.pth"
    if resume and internal_resume.is_file():
        command += ["--resume-checkpoint", str(internal_resume)]
    elif parameters.get("initial_checkpoint"):
        command += ["--initial-checkpoint", str(parameters["initial_checkpoint"])]
    elif parameters.get("resume_checkpoint"):
        command += ["--resume-checkpoint", str(parameters["resume_checkpoint"])]
    elif parameters.get("coco_pretrained_checkpoint"):
        command += [
            "--coco-pretrained-checkpoint",
            str(parameters["coco_pretrained_checkpoint"]),
            "--architecture-checkpoint",
            str(parameters["architecture_checkpoint"]),
        ]
    else:
        command += [
            "--random-initialization",
            "--architecture-checkpoint",
            str(parameters["architecture_checkpoint"]),
        ]
    if parameters.get("maximum_samples") is not None:
        command += ["--maximum-samples", str(parameters["maximum_samples"])]
    started = time.time()
    run_command(command, stage_root / "logs" / "vistr_train.log")
    summary = checked_summary(summary_path, {"success": True})
    checked_output_files(stage_root, summary)
    history = summary.get("history", [])
    if not history or not all(np_is_finite_number(item.get("loss")) for item in history):
        raise RuntimeError("VisTR training did not report finite loss history")
    manifest_path = _deliver_model(config, "vistr", stage_root, summary)
    atomic_json(status_path, {"success": True, "started_at": started,
                              "finished_at": time.time(), "summary": str(summary_path),
                              "model_manifest": str(manifest_path)})


def np_is_finite_number(value: Any) -> bool:
    """验证训练摘要数值，拒绝 NaN/Inf 被 JSON 当作正常指标。"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return number == number and number not in (float("inf"), float("-inf"))


def run_reid_dataset(config: PipelineConfig, resume: bool) -> None:
    """按显式完整会话生成多视角身份裁剪，禁止帧级随机拆分造成泄漏。"""

    parameters = config.raw["training"]["reid"]
    sessions = parameters.get("sessions", [])
    if not sessions:
        raise ConfigurationError("reid_dataset stage requires training.reid.sessions")
    stage_root = config.output_dir / "training" / "reid_dataset"
    status_path = stage_root / "status.json"
    summary_path = stage_root / "dataset_summary.json"
    plan_path = stage_root / "dataset_plan.json"
    plan = {
        "schema_version": 1,
        # 相机顺序直接决定多视角拼接布局，必须与正式推理配置完全一致。
        "camera_order": [str(camera["name"]) for camera in config.cameras],
        "animal_ids": [str(value) for value in config.raw["dataset"]["animal_ids"]],
        "image_size": int(parameters.get("image_size", 224)),
        "frame_stride": int(parameters.get("frame_stride", 1)),
        "maximum_frames": parameters.get("maximum_frames"),
        "sessions": sessions,
    }
    stage_root.mkdir(parents=True, exist_ok=True)
    atomic_json(plan_path, plan)
    # 即使已有成功状态也重新运行轻量完整性检查：已有裁剪会被逐张解码并计为
    # resumed，不会重复写；输入内容变化和残留旧样本都会导致非零退出。
    atomic_json(
        status_path,
        {
            "success": False,
            "resume_requested": resume,
            "failure_note": "Stage is incomplete until the builder and validation finish",
        },
    )
    command = [
        sys.executable,
        "-m", "training.datasets.reid",
        "--plan",
        str(plan_path),
        "--output-dir",
        str(stage_root),
    ]
    started = time.time()
    run_command(command, stage_root / "logs" / "reid_dataset.log")
    summary = checked_summary(
        summary_path,
        {
            "success": True,
            "camera_count": len(config.cameras),
            "animal_count": len(config.raw["dataset"]["animal_ids"]),
            "class_names": [
                str(value) for value in config.raw["dataset"]["animal_ids"]
            ],
            "session_count": len(sessions),
        },
    )
    checked_output_files(stage_root, summary)
    split_counts = summary.get("split_crop_counts", {})
    if int(split_counts.get("train", 0)) < 1 or int(split_counts.get("val", 0)) < 1:
        raise RuntimeError("ReID dataset did not produce non-empty train and val crops")
    atomic_json(
        status_path,
        {
            "success": True,
            "started_at": started,
            "finished_at": time.time(),
            "summary": str(summary_path),
            "crop_count": int(summary["crop_count"]),
            "split_crop_counts": split_counts,
        },
    )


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
    command = [sys.executable, "-m", "training.datasets.reid_manifest"]
    sources = [Path(value).resolve() for value in parameters.get("source_roots", [])]
    if parameters.get("sessions"):
        generated = (config.output_dir / "training" / "reid_dataset").resolve()
        if generated not in sources:
            sources.append(generated)
    if not sources:
        raise RuntimeError("ReID manifest has no generated or pre-cropped source roots")
    for source in sources:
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
            _deliver_model(config, "reid", stage_root, summary)
            print("resume: validated ReID training outputs")
            return
    manifest = config.output_dir / "training" / "reid_manifest" / "manifest.csv"
    if not manifest.is_file():
        raise RuntimeError(f"ReID training requires manifest: {manifest}")
    command = [
        sys.executable, "-m", "training.reid.train",
        "--manifest", str(manifest), "--output-dir", str(stage_root),
        "--device", device, "--epochs", str(parameters["epochs"]),
        "--batch-size", str(parameters["batch_size"]),
        "--workers", str(parameters["workers"]),
        "--prefetch-factor", str(parameters.get("prefetch_factor", 2)),
        "--checkpoint-every", str(parameters.get("checkpoint_every", 1)),
        "--learning-rate", str(parameters.get("learning_rate", 1e-4)),
        "--weight-decay", str(parameters.get("weight_decay", 1e-5)),
        "--label-smoothing", str(parameters.get("label_smoothing", 0.0)),
        "--random-seed", str(parameters.get("random_seed", 1234)),
    ]
    if parameters.get("backbone_learning_rate") is not None:
        command += [
            "--backbone-learning-rate", str(parameters["backbone_learning_rate"])
        ]
    internal_resume = stage_root / "last_training_checkpoint.pt"
    if resume and internal_resume.is_file():
        command += ["--resume-checkpoint", str(internal_resume)]
    elif parameters.get("initial_checkpoint"):
        command += ["--initial-checkpoint", str(parameters["initial_checkpoint"])]
    elif parameters.get("resume_checkpoint"):
        command += ["--resume-checkpoint", str(parameters["resume_checkpoint"])]
    elif parameters.get("imagenet_checkpoint"):
        command += ["--imagenet-checkpoint", str(parameters["imagenet_checkpoint"])]
    else:
        command.append("--random-initialization")
    if bool(parameters.get("freeze_backbone", False)):
        command.append("--freeze-backbone")
    # 加速开关逐项显式透传并写入训练摘要，不能在代码内根据GPU型号静默改变数值模式。
    for key, option in (
        ("amp", "--amp"),
        ("channels_last", "--channels-last"),
        ("allow_tf32", "--allow-tf32"),
        ("cudnn_benchmark", "--cudnn-benchmark"),
    ):
        if bool(parameters.get(key, False)):
            command.append(option)
    # 四相机拼接图的左右位置具有语义；配置为 false 时必须关闭水平翻转。
    if not bool(parameters.get("horizontal_flip", True)):
        command.append("--no-horizontal-flip")
    started = time.time()
    run_command(command, stage_root / "logs" / "reid_train.log")
    summary = checked_summary(summary_path, {"success": True})
    checked_output_files(stage_root, summary)
    final_metrics = summary.get("final_metrics", {})
    if not all(np_is_finite_number(final_metrics.get(key)) for key in
               ("train_loss", "train_accuracy", "val_loss", "val_accuracy")):
        raise RuntimeError("ReID training did not report finite final metrics")
    manifest_path = _deliver_model(config, "reid", stage_root, summary)
    atomic_json(status_path, {"success": True, "started_at": started,
                              "finished_at": time.time(), "summary": str(summary_path),
                              "model_manifest": str(manifest_path)})


def run_dlc_dataset(config: PipelineConfig, resume: bool) -> None:
    """由姿态初值和 crop 创建标准 DLC 工程，供人工修正关键点。"""
    camera, start, count = training_source(config)
    parameters = config.raw["training"]["dlc"]
    stage_root = config.output_dir / "training" / "dlc_project"
    status_path = stage_root / "status.json"
    external_config = parameters.get("project_config")
    if external_config:
        external_config = Path(external_config)
        if not external_config.is_file():
            raise RuntimeError(f"External DLC project config is missing: {external_config}")
        pose_configs = list(
            external_config.parent.glob("dlc-models/iteration-*/**/train/pose_cfg.yaml")
        )
        if len(pose_configs) != 1:
            raise RuntimeError(
                f"External DLC project needs one train pose_cfg.yaml: {pose_configs}"
            )
        summaries = list(external_config.parent.glob("*pose_project_summary.json"))
        if len(summaries) != 1:
            raise RuntimeError(
                f"External DLC project needs one published pose summary: {summaries}"
            )
        summary = json.loads(summaries[0].read_text(encoding="utf-8"))
        if not summary.get("success") or int(summary.get("training_image_count", 0)) < 1:
            raise RuntimeError("External DLC project summary is unsuccessful or empty")
        stage_root.mkdir(parents=True, exist_ok=True)
        montage = Path(summary["visualization"])
        if not montage.is_file():
            raise RuntimeError(f"External DLC montage is missing: {montage}")
        sample_root = stage_root / "external_samples"
        sample_root.mkdir(parents=True, exist_ok=True)
        copied_montage = sample_root / montage.name
        if not copied_montage.exists():
            shutil.copy2(montage, copied_montage)
        atomic_json(
            status_path,
            {
                "success": True,
                "external_project": True,
                "summary": str(summaries[0]),
                "dlc_config": str(external_config),
                "pose_config": str(pose_configs[0]),
                "training_image_count": int(summary["training_image_count"]),
            },
        )
        return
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
        sys.executable, "-m", "training.datasets.pose",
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
            _deliver_model(config, "dlc", stage_root, summary)
            print("resume: validated DLC training outputs")
            return
    command = [
        sys.executable, "-m", "training.pose.train",
        "--config", str(dlc_config), "--max-iterations", str(parameters["max_iterations"]),
        "--display-iterations", str(parameters["display_iterations"]),
        "--save-iterations", str(parameters["save_iterations"]),
        "--gpu", device.split(":", 1)[1],
    ]
    internal_snapshots = sorted(
        dlc_config.parent.glob("dlc-models/iteration-*/**/train/snapshot-*.index"),
        key=lambda path: int(path.stem.rsplit("-", 1)[1]),
    )
    if resume and internal_snapshots:
        command += [
            "--resume-checkpoint-prefix",
            str(internal_snapshots[-1])[: -len(".index")],
        ]
    elif parameters.get("initial_checkpoint_prefix"):
        command += ["--initial-checkpoint-prefix", str(parameters["initial_checkpoint_prefix"])]
    elif parameters.get("resume_checkpoint_prefix"):
        command += ["--resume-checkpoint-prefix", str(parameters["resume_checkpoint_prefix"])]
    else:
        command.append("--default-backbone-initialization")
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
    # 把外部 DLC 工程中的学习曲线汇总回统一 stage，供可视化和验收工具读取。
    learning_files = sorted(dlc_config.parent.rglob("learning_stats.csv"))
    history = []
    if learning_files:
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
    summary["history"] = history
    atomic_json(stage_root / "training_summary.json", summary)
    manifest_path = _deliver_model(config, "dlc", stage_root, summary)
    atomic_json(status_path, {"success": True, "started_at": started,
                              "finished_at": time.time(), "summary": str(summary_path),
                              "latest_snapshot": summary["latest_snapshot"],
                              "model_manifest": str(manifest_path)})
