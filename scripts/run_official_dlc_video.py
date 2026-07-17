#!/usr/bin/env python3
"""Run the released SBeA DeepLabCut checkpoint over one full camera video."""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_util

from run_official_dlc_crop import KEYPOINT_NAMES, square_crop


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-prefix", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--segmentation-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Must be 1: the released training graph fixes fifo_queue_Dequeue batch dimension to 1",
    )
    parser.add_argument("--crop-size", type=int, default=320)
    parser.add_argument("--padding", type=float, default=0.2)
    parser.add_argument("--locref-stdev", type=float, default=7.2801)
    parser.add_argument(
        "--keypoint-names",
        help="Comma-separated names in model output order; defaults to the 16 released bodyparts",
    )
    return parser.parse_args()


def decode_predictions(
    part_logits: np.ndarray,
    locref: np.ndarray,
    crop_boxes: np.ndarray,
    crop_size: int,
    locref_stdev: float,
    keypoint_count: int,
) -> np.ndarray:
    heatmaps = 1.0 / (1.0 + np.exp(-part_logits))
    offsets = locref.reshape(*locref.shape[:3], -1, 2) * locref_stdev
    if heatmaps.shape[-1] != keypoint_count:
        raise RuntimeError(f"Configured {keypoint_count} keypoints, model returned {heatmaps.shape}")
    stride_y = crop_size / heatmaps.shape[1]
    stride_x = crop_size / heatmaps.shape[2]
    output = np.empty((heatmaps.shape[0], keypoint_count, 3), dtype=np.float32)
    for sample in range(heatmaps.shape[0]):
        x1, y1, x2, y2 = crop_boxes[sample]
        crop_width = x2 - x1
        crop_height = y2 - y1
        for keypoint in range(keypoint_count):
            flat_index = int(np.argmax(heatmaps[sample, :, :, keypoint]))
            grid_y, grid_x = np.unravel_index(flat_index, heatmaps.shape[1:3])
            offset_x, offset_y = offsets[sample, grid_y, grid_x, keypoint]
            network_x = (grid_x + 0.5) * stride_x + float(offset_x)
            network_y = (grid_y + 0.5) * stride_y + float(offset_y)
            output[sample, keypoint] = (
                x1 + network_x / crop_size * crop_width,
                y1 + network_y / crop_size * crop_height,
                heatmaps[sample, grid_y, grid_x, keypoint],
            )
    return output


def write_dlc_csv(
    path: Path, points: np.ndarray, instance: int, keypoint_names: list[str]
) -> None:
    scorer = "DLC_resnet50_shank3resolution1kMay24shuffle1_1030000"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scorer"] + [scorer] * (len(keypoint_names) * 3))
        writer.writerow(["bodyparts"] + [name for name in keypoint_names for _ in range(3)])
        writer.writerow(["coords"] + [axis for _ in keypoint_names for axis in ("x", "y", "likelihood")])
        for frame_index, frame_points in enumerate(points[:, instance]):
            writer.writerow([frame_index] + frame_points.reshape(-1).tolist())


def main() -> int:
    args = parse_args()
    if args.batch_size != 1:
        raise ValueError(
            "The released graph fixes fifo_queue_Dequeue to shape (1,None,None,3); "
            "--batch-size must be 1"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")
    import tensorflow as tf

    tf.compat.v1.disable_eager_execution()
    segmentation = json.loads(args.segmentation_json.read_text(encoding="utf-8"))
    segmentations = segmentation["annotations"][0]["segmentations"]
    keypoint_names = (
        [value.strip() for value in args.keypoint_names.split(",") if value.strip()]
        if args.keypoint_names
        else list(KEYPOINT_NAMES)
    )
    if not segmentations or not segmentations[0]:
        raise RuntimeError("Segmentation JSON contains no instances")
    instance_count = len(segmentations[0])
    for frame_index, frame_segmentations in enumerate(segmentations):
        if len(frame_segmentations) != instance_count:
            raise RuntimeError(
                f"Instance count changes at frame {frame_index}: "
                f"{len(frame_segmentations)} != {instance_count}"
            )
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")
    video_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if args.start_frame < 0 or args.start_frame >= video_frames:
        raise RuntimeError(
            f"start-frame {args.start_frame} outside video with {video_frames} frames"
        )
    capture.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)
    frame_count = min(video_frames - args.start_frame, len(segmentations))
    if args.max_frames is not None:
        frame_count = min(frame_count, args.max_frames)
    if frame_count < 1:
        raise RuntimeError("No frames to process")

    prefix = str(args.checkpoint_prefix)
    graph = tf.Graph()
    with graph.as_default():
        saver = tf.compat.v1.train.import_meta_graph(prefix + ".meta", clear_devices=True)
    input_tensor = graph.get_tensor_by_name("fifo_queue_Dequeue:0")
    part_logits_tensor = graph.get_tensor_by_name("pose/part_pred/block4/BiasAdd:0")
    locref_tensor = graph.get_tensor_by_name("pose/locref_pred/block4/BiasAdd:0")
    config = tf.compat.v1.ConfigProto()
    config.gpu_options.allow_growth = True

    points = np.full(
        (frame_count, instance_count, len(keypoint_names), 3), np.nan, dtype=np.float32
    )
    crop_boxes = np.zeros((frame_count, instance_count, 4), dtype=np.int32)
    pending_images: list[np.ndarray] = []
    pending_boxes: list[list[int]] = []
    pending_indices: list[tuple[int, int]] = []
    started = time.perf_counter()

    def flush(session: "tf.compat.v1.Session") -> None:
        if not pending_images:
            return
        network_input = np.asarray(pending_images, dtype=np.float32)
        part_logits, locref = session.run(
            [part_logits_tensor, locref_tensor], feed_dict={input_tensor: network_input}
        )
        decoded = decode_predictions(
            part_logits,
            locref,
            np.asarray(pending_boxes),
            args.crop_size,
            args.locref_stdev,
            len(keypoint_names),
        )
        for sample_index, (frame_index, instance) in enumerate(pending_indices):
            points[frame_index, instance] = decoded[sample_index]
        pending_images.clear()
        pending_boxes.clear()
        pending_indices.clear()

    with tf.compat.v1.Session(graph=graph, config=config) as session:
        saver.restore(session, prefix)
        for frame_index in range(frame_count):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Cannot read frame {frame_index}: {args.video}")
            for instance in range(instance_count):
                rle = segmentations[frame_index][instance]
                if rle is None:
                    raise RuntimeError(f"Empty RLE at frame {frame_index}, instance {instance}")
                mask = mask_util.decode(rle).astype(bool)
                crop_bgr, crop_box = square_crop(frame, mask, args.padding)
                crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                network_rgb = cv2.resize(
                    crop_rgb,
                    (args.crop_size, args.crop_size),
                    interpolation=cv2.INTER_LINEAR,
                )
                pending_images.append(network_rgb)
                pending_boxes.append(crop_box)
                pending_indices.append((frame_index, instance))
                crop_boxes[frame_index, instance] = crop_box
                if len(pending_images) >= args.batch_size:
                    flush(session)
            if (frame_index + 1) % 100 == 0:
                print(f"processed_frames={frame_index + 1}/{frame_count}", flush=True)
        flush(session)
    capture.release()

    if not np.isfinite(points).all():
        bad = int((~np.isfinite(points)).sum())
        raise RuntimeError(f"Pose output contains {bad} non-finite values")
    elapsed = time.perf_counter() - started
    np.savez_compressed(
        args.output_dir / "dlc_video_poses.npz",
        keypoints=points,
        crop_boxes=crop_boxes,
        keypoint_names=np.asarray(keypoint_names),
    )
    for instance in range(instance_count):
        write_dlc_csv(
            args.output_dir / f"masked-{instance + 1}-dlc.csv",
            points,
            instance,
            keypoint_names,
        )
    summary = {
        "video": str(args.video),
        "segmentation_json": str(args.segmentation_json),
        "checkpoint_prefix": prefix,
        "frame_count": frame_count,
        "source_frame_start": args.start_frame,
        "source_frame_stop": args.start_frame + frame_count,
        "instance_count": instance_count,
        "keypoint_count": len(keypoint_names),
        "output_shape": list(points.shape),
        "nan_count": int(np.isnan(points).sum()),
        "score_mean": float(points[..., 2].mean()),
        "score_minimum": float(points[..., 2].min()),
        "score_below_0_5_fraction": float((points[..., 2] < 0.5).mean()),
        "batch_size": args.batch_size,
        "elapsed_seconds": elapsed,
        "frames_per_second": frame_count / elapsed,
        "locref_stdev": args.locref_stdev,
        "locref_stdev_source": "DeepLabCut 2.x default; official pose_cfg.yaml is absent",
        "graph_input_tensor": input_tensor.name,
        "tensorflow": tf.__version__,
        "gpu_devices": [device.name for device in tf.config.list_physical_devices("GPU")],
    }
    (args.output_dir / "dlc_video_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
