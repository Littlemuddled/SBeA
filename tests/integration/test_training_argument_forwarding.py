#!/usr/bin/env python3
"""验证统一流水线把关键训练参数原样传给底层训练入口。"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sbea.config import PipelineConfig
from training import pipeline as training_stage


def option(command: list[str], name: str) -> str:
    """读取单值CLI选项；重复、缺失或没有值都视为编排错误。"""

    positions = [index for index, value in enumerate(command) if value == name]
    if len(positions) != 1 or positions[0] + 1 >= len(command):
        raise AssertionError(f"Expected one {name} in command: {command}")
    return command[positions[0] + 1]


def main() -> int:
    captured: list[list[str]] = []

    def fake_run_command(
        command: list[str], log_path: Path, environment: dict[str, str] | None = None
    ) -> None:
        """不启动训练，只写出阶段编排器要求的最小非空产物。"""

        del log_path, environment
        captured.append(command)
        output_dir = Path(option(command, "--output-dir"))
        output_dir.mkdir(parents=True, exist_ok=True)
        artifact = output_dir / "argument_forwarding_probe.bin"
        artifact.write_bytes(b"verified")
        module = command[2] if len(command) > 2 and command[1] == "-m" else ""
        if module == "training.datasets.coca":
            montage = output_dir / "coca_source_backgrounds.jpg"
            if not cv2.imwrite(
                str(montage), np.full((80, 120, 3), 127, dtype=np.uint8)
            ):
                raise RuntimeError("Cannot create COCA forwarding montage")
            summary = {
                "success": True,
                "animal_count": 3,
                "source_mode": "session_manifest",
                "background_mode": "source_session_sampled_masked_median",
                "background_sample_count_requested": 120,
                "minimum_visible_mask_fraction_configured": 0.07,
                "visible_to_full_ratio_min": 0.08,
                "split_session_overlap": False,
                "source_backgrounds": [{"source_name": "fixture"}],
                "overlap_frame_count": 1,
                "output_files": [artifact.name, montage.name],
            }
            (output_dir / "coca_summary.json").write_text(
                json.dumps(summary), encoding="utf-8"
            )
            return
        if module == "training.segmentation.train_vistr":
            (output_dir / "checkpoint.pth").write_bytes(b"vistr")
            summary = {
                "success": True,
                "history": [{"loss": 1.0}],
                "output_files": [artifact.name, "checkpoint.pth"],
            }
        elif module == "training.reid.train":
            (output_dir / "best_model_state.pt").write_bytes(b"reid")
            summary = {
                "success": True,
                "class_names": ["mouse_1", "mouse_2", "mouse_3"],
                "class_to_index": {"mouse_1": 0, "mouse_2": 1, "mouse_3": 2},
                "best_val_accuracy": 0.5,
                "final_metrics": {
                    "train_loss": 1.0,
                    "train_accuracy": 0.5,
                    "val_loss": 1.0,
                    "val_accuracy": 0.5,
                },
                "output_files": [artifact.name, "best_model_state.pt"],
            }
        else:
            raise AssertionError(f"Unexpected command: {command}")
        (output_dir / "training_summary.json").write_text(
            json.dumps(summary), encoding="utf-8"
        )

    original_run_command = training_stage.run_command
    training_stage.run_command = fake_run_command
    try:
        with tempfile.TemporaryDirectory(prefix="sbea-training-forward-") as temporary:
            output_root = Path(temporary) / "output"
            config = PipelineConfig(
                path=Path(temporary) / "config.yaml",
                raw={
                    "project": {"output_dir": str(output_root)},
                    "dataset": {
                        "animal_count": 3,
                        "animal_ids": ["mouse_1", "mouse_2", "mouse_3"],
                        "cameras": [
                            {
                                "name": "top",
                                "video": "/dataset/top.mp4",
                                "sync_offset_frames": 0,
                            }
                        ],
                    },
                    "inference": {"segmentation_clip_length": 9},
                    "training": {
                        "source_camera": "top",
                        "frame_start": 0,
                        "frame_count": 900,
                        "coca": {
                            "category_name": "mouse",
                            "source_manifest": "/dataset/coca_sources.json",
                            "background_sample_count": 120,
                            "minimum_visible_mask_fraction": 0.07,
                            "maximum_trajectory_attempts": 16,
                            "random_seed": 42,
                        },
                        "vistr": {
                            "dataset_root": "/dataset/vistr",
                            "initial_checkpoint": "/models/vistr.pth",
                            "epochs": 30,
                            "batch_size": 1,
                            "workers": 8,
                            "learning_rate": 1e-4,
                            "backbone_learning_rate": 1e-5,
                            "random_seed": 42,
                            "maximum_samples": None,
                        },
                        "reid": {
                            "initial_checkpoint": None,
                            "resume_checkpoint": None,
                            "imagenet_checkpoint": "/models/efficientnet-b4.pth",
                            "epochs": 60,
                            "batch_size": 64,
                            "workers": 8,
                            "prefetch_factor": 4,
                            "checkpoint_every": 5,
                            "amp": True,
                            "channels_last": True,
                            "allow_tf32": True,
                            "cudnn_benchmark": True,
                            "learning_rate": 1e-4,
                            "backbone_learning_rate": 1e-5,
                            "weight_decay": 1e-4,
                            "label_smoothing": 0.1,
                            "horizontal_flip": False,
                            "freeze_backbone": False,
                            "random_seed": 20260719,
                        },
                    },
                },
            )

            training_stage.run_coca_dataset(config, resume=False)
            training_stage.run_vistr_train(config, "cuda:0", resume=False)
            manifest = output_root / "training" / "reid_manifest" / "manifest.csv"
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text("path,label,split\n", encoding="utf-8")
            training_stage.run_reid_train(config, "cuda:0", resume=False)

            coca_command, vistr_command, reid_command = captured
            expected_coca = {
                "--background-sample-count": "120",
                "--minimum-visible-mask-fraction": "0.07",
                "--maximum-trajectory-attempts": "16",
                "--target-animal-count": "3",
            }
            for name, expected in expected_coca.items():
                actual = option(coca_command, name)
                if actual != expected:
                    raise AssertionError(f"COCA {name}: {actual!r} != {expected!r}")
            expected_vistr = {
                "--epochs": "30",
                "--learning-rate": "0.0001",
                "--backbone-learning-rate": "1e-05",
                "--instances-per-frame": "3",
            }
            for name, expected in expected_vistr.items():
                actual = option(vistr_command, name)
                if actual != expected:
                    raise AssertionError(f"VisTR {name}: {actual!r} != {expected!r}")

            expected_reid = {
                "--epochs": "60",
                "--learning-rate": "0.0001",
                "--backbone-learning-rate": "1e-05",
                "--weight-decay": "0.0001",
                "--label-smoothing": "0.1",
                "--imagenet-checkpoint": "/models/efficientnet-b4.pth",
                "--prefetch-factor": "4",
                "--checkpoint-every": "5",
            }
            for name, expected in expected_reid.items():
                actual = option(reid_command, name)
                if actual != expected:
                    raise AssertionError(f"ReID {name}: {actual!r} != {expected!r}")
            if reid_command.count("--no-horizontal-flip") != 1:
                raise AssertionError("ReID command did not disable horizontal flip exactly once")
            for option_name in (
                "--amp", "--channels-last", "--allow-tf32", "--cudnn-benchmark"
            ):
                if reid_command.count(option_name) != 1:
                    raise AssertionError(
                        f"ReID acceleration option not forwarded exactly once: {option_name}"
                    )
    finally:
        training_stage.run_command = original_run_command

    print(
        json.dumps(
            {
                "success": True,
                "captured_commands": len(captured),
                "coca_background_quality_arguments_forwarded": True,
                "vistr_hyperparameters_forwarded": True,
                "reid_hyperparameters_forwarded": True,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
