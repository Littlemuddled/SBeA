#!/usr/bin/env python3
"""自定义ReID多视角会话构建、可视化、恢复和来源防篡改回归。"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_util


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.data_tools.reid_custom import (
    build_custom_reid_dataset,
    build_custom_reid_session,
)
from sbea_linux.config import PipelineConfig
from sbea_linux.pipeline.stages.training import run_reid_dataset, run_reid_manifest
from sbea_linux.visualization import generate_stage_visualizations


def write_fixture(
    root: Path, camera_count: int = 3, frame_count: int = 5, seed: int = 0
) -> tuple[list[Path], list[Path]]:
    root.mkdir(parents=True, exist_ok=True)
    videos = []
    segmentations = []
    for camera in range(camera_count):
        video = root / f"camera_{camera}.mp4"
        writer = cv2.VideoWriter(
            str(video), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (80, 64)
        )
        if not writer.isOpened():
            raise RuntimeError("Cannot open synthetic ReID video writer")
        frames = []
        for frame_index in range(frame_count):
            image = np.full(
                (64, 80, 3), 20 + camera * 20 + seed * 3, dtype=np.uint8
            )
            # camera和session使用互不重叠的位移，确保每个mask夹具内容确实唯一。
            x0 = 8 + frame_index * 2 + camera * 3 + seed * 7
            cv2.rectangle(image, (x0, 18), (x0 + 24, 46), (80, 180, 230), -1)
            writer.write(image)
            mask = np.zeros((64, 80), dtype=np.uint8)
            mask[18:47, x0 : x0 + 25] = 1
            encoded = mask_util.encode(np.asfortranarray(mask))
            encoded["counts"] = encoded["counts"].decode("ascii")
            frames.append([encoded])
        writer.release()
        segmentation = root / f"camera_{camera}.json"
        segmentation.write_text(
            json.dumps({"annotations": [{"segmentations": frames}]}), encoding="utf-8"
        )
        videos.append(video)
        segmentations.append(segmentation)
    return videos, segmentations


def session_entry(
    name: str,
    animal_id: str,
    split: str,
    videos: list[Path],
    segmentations: list[Path],
) -> dict:
    return {
        "name": name,
        "animal_id": animal_id,
        "split": split,
        "frame_stride": 2,
        "cameras": {
            f"camera_{index}": {
                "video": str(video),
                "segmentation_json": str(segmentation),
                "video_start_frame": 0,
                "segmentation_start_index": 0,
            }
            for index, (video, segmentation) in enumerate(zip(videos, segmentations))
        },
    }


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sbea-reid-custom-data-") as temporary:
        root = Path(temporary)
        videos, segmentations = write_fixture(root)
        output = root / "dataset"
        first = build_custom_reid_session(
            videos=videos,
            segmentations=segmentations,
            output_root=output,
            record="day01_train",
            animal_id="mouse_01",
            split="train",
            image_size=96,
            frame_stride=2,
        )
        if first["selected_frame_count"] != 3 or first["written_count"] != 3:
            raise AssertionError(first)
        if list((output / "val").glob("**/*.jpg")) or list((output / "test").glob("**/*.jpg")):
            raise AssertionError("One explicit train session leaked crops into val/test")
        crop = cv2.imread(first["first_crop"], cv2.IMREAD_COLOR)
        montage = cv2.imread(first["visualization"], cv2.IMREAD_COLOR)
        if crop is None or crop.shape[:2] != (96, 96) or montage is None:
            raise AssertionError("ReID crop or montage is invalid")
        resumed = build_custom_reid_session(
            videos=videos,
            segmentations=segmentations,
            output_root=output,
            record="day01_train",
            animal_id="mouse_01",
            split="train",
            image_size=96,
            frame_stride=2,
        )
        if resumed["written_count"] != 0 or resumed["resumed_count"] != 3:
            raise AssertionError(resumed)
        payload = json.loads(segmentations[0].read_text(encoding="utf-8"))
        payload["tamper_probe"] = True
        segmentations[0].write_text(json.dumps(payload), encoding="utf-8")
        try:
            build_custom_reid_session(
                videos=videos,
                segmentations=segmentations,
                output_root=output,
                record="day01_train",
                animal_id="mouse_01",
                split="train",
                image_size=96,
                frame_stride=2,
            )
        except RuntimeError as error:
            if "changed inputs/parameters" not in str(error):
                raise
        else:
            raise AssertionError("Changed ReID segmentation reused old crops")

        # 数据集级入口必须以完整会话构造两个身份的train/val，并在开始写裁剪前
        # 识别同内容文件被复制或改名后跨split复用。
        session_sources = {}
        for index, key in enumerate(
            ("mouse01_train", "mouse02_train", "mouse01_val", "mouse02_val"),
            start=1,
        ):
            session_sources[key] = write_fixture(root / key, seed=index)
        sessions = [
            session_entry(
                "mouse01_day01_train", "mouse_01", "train", *session_sources["mouse01_train"]
            ),
            session_entry(
                "mouse02_day01_train", "mouse_02", "train", *session_sources["mouse02_train"]
            ),
            session_entry(
                "mouse01_day02_val", "mouse_01", "val", *session_sources["mouse01_val"]
            ),
            session_entry(
                "mouse02_day02_val", "mouse_02", "val", *session_sources["mouse02_val"]
            ),
        ]
        dataset_output = root / "complete_dataset"
        dataset = build_custom_reid_dataset(
            sessions=sessions,
            camera_order=["camera_0", "camera_1", "camera_2"],
            expected_animal_ids=["mouse_01", "mouse_02"],
            output_root=dataset_output,
            image_size=96,
        )
        if dataset["crop_count"] != 12 or dataset["split_crop_counts"] != {
            "train": 6,
            "val": 6,
            "test": 0,
        }:
            raise AssertionError(dataset)
        resumed_dataset = build_custom_reid_dataset(
            sessions=sessions,
            camera_order=["camera_0", "camera_1", "camera_2"],
            expected_animal_ids=["mouse_01", "mouse_02"],
            output_root=dataset_output,
            image_size=96,
        )
        if any(
            summary["written_count"] != 0 or summary["resumed_count"] != 3
            for summary in resumed_dataset["session_summaries"]
        ):
            raise AssertionError(resumed_dataset)

        # 不能只验证底层函数；统一stage、自动manifest消费和强制可视化也要走真实子进程。
        pipeline_output = root / "pipeline_output"
        pipeline_config = PipelineConfig(
            path=root / "pipeline_fixture.yaml",
            raw={
                "project": {"output_dir": str(pipeline_output)},
                "dataset": {
                    "fps": 20.0,
                    "animal_count": 2,
                    "animal_ids": ["mouse_01", "mouse_02"],
                    "cameras": [
                        {"name": "camera_0"},
                        {"name": "camera_1"},
                        {"name": "camera_2"},
                    ],
                },
                "training": {
                    "reid": {
                        "source_roots": [],
                        "sessions": sessions,
                        "image_size": 96,
                        "frame_stride": 1,
                        "maximum_frames": None,
                    }
                },
                "visualization": {
                    "enabled": True,
                    "required": True,
                    "sample_count": 8,
                    "max_video_frames": 30,
                    "video_fps": 20.0,
                },
            },
        )
        run_reid_dataset(pipeline_config, resume=False)
        dataset_visuals = generate_stage_visualizations(
            pipeline_config, "reid_dataset"
        )
        run_reid_manifest(pipeline_config, resume=False)
        manifest_visuals = generate_stage_visualizations(
            pipeline_config, "reid_manifest"
        )
        pipeline_summary = json.loads(
            (
                pipeline_output
                / "training"
                / "reid_dataset"
                / "dataset_summary.json"
            ).read_text(encoding="utf-8")
        )
        manifest_rows = (
            pipeline_output / "training" / "reid_manifest" / "manifest.csv"
        ).read_text(encoding="utf-8").strip().splitlines()
        if (
            pipeline_summary["crop_count"] != 12
            or len(manifest_rows) != 13
            or not dataset_visuals["output_files"]
            or not manifest_visuals["output_files"]
        ):
            raise AssertionError(
                {
                    "summary": pipeline_summary,
                    "manifest_rows": len(manifest_rows),
                    "dataset_visuals": dataset_visuals,
                    "manifest_visuals": manifest_visuals,
                }
            )
        run_reid_dataset(pipeline_config, resume=True)

        leaked_sessions = list(sessions)
        leaked_sessions[2] = session_entry(
            "mouse01_copied_to_val",
            "mouse_01",
            "val",
            *session_sources["mouse01_train"],
        )
        try:
            build_custom_reid_dataset(
                sessions=leaked_sessions,
                camera_order=["camera_0", "camera_1", "camera_2"],
                expected_animal_ids=["mouse_01", "mouse_02"],
                output_root=root / "leakage_probe",
                image_size=96,
            )
        except RuntimeError as error:
            if "source video content is reused" not in str(error):
                raise
        else:
            raise AssertionError("Copied ReID session content leaked across splits")

        stray = dataset_output / "train" / "mouse_01" / "stale_old_crop.jpg"
        stray.write_bytes(Path(dataset["session_summaries"][0]["first_crop"]).read_bytes())
        try:
            build_custom_reid_dataset(
                sessions=sessions,
                camera_order=["camera_0", "camera_1", "camera_2"],
                expected_animal_ids=["mouse_01", "mouse_02"],
                output_root=dataset_output,
                image_size=96,
            )
        except RuntimeError as error:
            if "crop inventory mismatch" not in str(error):
                raise
        else:
            raise AssertionError("Stale ReID crop was silently included")

    print(
        json.dumps(
            {
                "success": True,
                "camera_count": 3,
                "selected_frames": 3,
                "explicit_split_no_leakage": True,
                "resume_validated": True,
                "input_tamper_rejected": True,
                "crop_and_montage_decoded": True,
                "complete_train_val_sessions": True,
                "dataset_resume_validated": True,
                "copied_content_leakage_rejected": True,
                "stale_crop_rejected": True,
                "pipeline_stage_and_manifest_validated": True,
                "pipeline_visualizations_validated": True,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
