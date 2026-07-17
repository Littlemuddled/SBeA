#!/usr/bin/env python3
"""Build a Linux DeepLabCut project from SBeA crop boxes and pose labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--pose-npz", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--project-name", default="sbea_pose")
    parser.add_argument("--scorer", default="sbea")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--maximum-frames", type=int)
    parser.add_argument("--crop-size", type=int, default=320)
    parser.add_argument("--training-fraction", type=float, default=0.8)
    parser.add_argument("--create-training-dataset", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.start_frame < 0 or args.crop_size < 32:
        raise ValueError("start-frame and crop-size are invalid")
    if not 0 < args.training_fraction < 1:
        raise ValueError("training-fraction must be between zero and one")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    import deeplabcut
    from deeplabcut.utils import auxiliaryfunctions

    existing = list(args.output_dir.glob(f"{args.project_name}-{args.scorer}-*/config.yaml"))
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing DLC project: {existing[0]}")
    config_path = Path(
        deeplabcut.create_new_project(
            args.project_name,
            args.scorer,
            [str(args.video.resolve())],
            working_directory=str(args.output_dir.resolve()),
            copy_videos=False,
        )
    )
    project_root = config_path.parent
    pose = np.load(args.pose_npz)
    points = np.asarray(pose["keypoints"], dtype=np.float64)
    boxes = np.asarray(pose["crop_boxes"], dtype=np.int64)
    names = [str(value) for value in pose["keypoint_names"].tolist()]
    if points.ndim != 4 or points.shape[-1] < 2 or boxes.shape != points.shape[:2] + (4,):
        raise ValueError("Expected keypoints (frame,instance,keypoint,3) and matching crop_boxes")
    if points.shape[2] != len(names) or not np.isfinite(points[..., :2]).all():
        raise ValueError("Keypoint names/coordinates are invalid")
    frame_count = points.shape[0]
    if args.maximum_frames is not None:
        if args.maximum_frames < 1:
            raise ValueError("maximum-frames must be positive")
        frame_count = min(frame_count, args.maximum_frames)

    video_stem = args.video.stem
    label_root = project_root / "labeled-data" / video_stem
    label_root.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)
    rows: list[np.ndarray] = []
    indices: list[str] = []
    for frame_index in range(frame_count):
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"Cannot read source frame {args.start_frame + frame_index}")
        height, width = frame.shape[:2]
        for instance in range(points.shape[1]):
            x1, y1, x2, y2 = boxes[frame_index, instance].tolist()
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise RuntimeError(f"Invalid crop box frame={frame_index}, instance={instance}")
            crop = cv2.resize(
                frame[y1:y2, x1:x2],
                (args.crop_size, args.crop_size),
                interpolation=cv2.INTER_LINEAR,
            )
            image_name = f"img{frame_index:06d}_mouse{instance:02d}.png"
            image_path = label_root / image_name
            if not cv2.imwrite(str(image_path), crop):
                raise RuntimeError(f"Cannot write training crop: {image_path}")
            xy = points[frame_index, instance, :, :2].copy()
            xy[:, 0] = (xy[:, 0] - x1) / (x2 - x1) * args.crop_size
            xy[:, 1] = (xy[:, 1] - y1) / (y2 - y1) * args.crop_size
            if not np.isfinite(xy).all():
                raise RuntimeError("Transformed labels contain non-finite values")
            rows.append(xy.reshape(-1))
            indices.append(f"labeled-data/{video_stem}/{image_name}")
    capture.release()

    columns = pd.MultiIndex.from_product(
        [[args.scorer], names, ["x", "y"]], names=["scorer", "bodyparts", "coords"]
    )
    table = pd.DataFrame(rows, index=indices, columns=columns)
    label_h5 = label_root / f"CollectedData_{args.scorer}.h5"
    table.to_hdf(label_h5, key="df_with_missing", mode="w")
    table.to_csv(label_root / f"CollectedData_{args.scorer}.csv")

    config = auxiliaryfunctions.read_config(str(config_path))
    config["bodyparts"] = names
    config["skeleton"] = [[names[i], names[i + 1]] for i in range(len(names) - 1)]
    config["TrainingFraction"] = [args.training_fraction]
    config["default_net_type"] = "resnet_50"
    config["default_augmenter"] = "default"
    config["batch_size"] = 1
    config["numframes2pick"] = len(rows)
    auxiliaryfunctions.write_config(str(config_path), config)

    if args.create_training_dataset:
        deeplabcut.create_training_dataset(
            str(config_path),
            num_shuffles=1,
            userfeedback=False,
            net_type="resnet_50",
            augmenter_type="default",
        )
    summary = {
        "config": str(config_path),
        "video": str(args.video),
        "source_pose": str(args.pose_npz),
        "source_frame_start": args.start_frame,
        "frame_count": frame_count,
        "instance_count": int(points.shape[1]),
        "training_image_count": len(rows),
        "keypoint_count": len(names),
        "crop_size": args.crop_size,
        "labels_source": "SBeA model predictions; manually correct before scientific training",
        "training_dataset_created": args.create_training_dataset,
    }
    (project_root / "sbea_training_project_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
