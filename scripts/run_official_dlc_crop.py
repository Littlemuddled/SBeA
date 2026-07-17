#!/usr/bin/env python3
"""Restore the released DLC TensorFlow graph and infer one segmented mouse crop."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_util


KEYPOINT_NAMES = [
    "nose",
    "left_ear",
    "right_ear",
    "neck",
    "left_front_limb",
    "right_front_limb",
    "left_hind_limb",
    "right_hind_limb",
    "left_front_claw",
    "right_front_claw",
    "left_hind_claw",
    "right_hind_claw",
    "back",
    "root_tail",
    "mid_tail",
    "tip_tail",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-prefix", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--segmentation-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--instance", type=int, default=0)
    parser.add_argument("--crop-size", type=int, default=320)
    parser.add_argument("--padding", type=float, default=0.2)
    parser.add_argument("--locref-stdev", type=float, default=7.2801)
    return parser.parse_args()


def read_frame(video: Path, frame_index: int) -> np.ndarray:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"Cannot read frame {frame_index}: {video}")
    return frame


def read_mask(path: Path, frame_index: int, instance_index: int) -> np.ndarray:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rle = payload["annotations"][0]["segmentations"][frame_index][instance_index]
    if rle is None:
        raise RuntimeError(f"Empty mask at frame {frame_index}, instance {instance_index}")
    return mask_util.decode(rle).astype(bool)


def square_crop(frame: np.ndarray, mask: np.ndarray, padding: float) -> tuple[np.ndarray, list[int]]:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise RuntimeError("Decoded segmentation mask is empty")
    center_x = (float(xs.min()) + float(xs.max())) / 2
    center_y = (float(ys.min()) + float(ys.max())) / 2
    side = max(float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)) * (1 + 2 * padding)
    side = max(32, int(np.ceil(side)))
    height, width = frame.shape[:2]
    x1 = int(round(center_x - side / 2))
    y1 = int(round(center_y - side / 2))
    x1 = min(max(0, x1), max(0, width - side))
    y1 = min(max(0, y1), max(0, height - side))
    x2 = min(width, x1 + side)
    y2 = min(height, y1 + side)
    return frame[y1:y2, x1:x2], [x1, y1, x2, y2]


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")
    import tensorflow as tf

    tf.compat.v1.disable_eager_execution()
    frame = read_frame(args.video, args.frame)
    mask = read_mask(args.segmentation_json, args.frame, args.instance)
    crop_bgr, crop_box = square_crop(frame, mask, args.padding)
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    network_rgb = cv2.resize(crop_rgb, (args.crop_size, args.crop_size), interpolation=cv2.INTER_LINEAR)

    prefix = str(args.checkpoint_prefix)
    graph = tf.Graph()
    with graph.as_default():
        saver = tf.compat.v1.train.import_meta_graph(prefix + ".meta", clear_devices=True)
    # The released .meta is a training graph: Placeholder:0 only feeds the
    # FIFOQueue enqueue op, while the pose network consumes the dequeue tensor.
    # Feeding the dequeue output directly creates an inference path without
    # requiring the four label placeholders or starting queue-runner threads.
    input_tensor = graph.get_tensor_by_name("fifo_queue_Dequeue:0")
    part_logits_tensor = graph.get_tensor_by_name("pose/part_pred/block4/BiasAdd:0")
    locref_tensor = graph.get_tensor_by_name("pose/locref_pred/block4/BiasAdd:0")
    config = tf.compat.v1.ConfigProto()
    config.gpu_options.allow_growth = True
    with tf.compat.v1.Session(graph=graph, config=config) as session:
        saver.restore(session, prefix)
        part_logits, locref = session.run(
            [part_logits_tensor, locref_tensor],
            feed_dict={input_tensor: network_rgb[np.newaxis].astype(np.float32)},
        )

    heatmaps = 1.0 / (1.0 + np.exp(-part_logits[0]))
    offsets = locref[0].reshape(locref.shape[1], locref.shape[2], -1, 2) * args.locref_stdev
    if heatmaps.shape[-1] != len(KEYPOINT_NAMES):
        raise RuntimeError(f"Expected 16 keypoints, got heatmap shape {heatmaps.shape}")
    stride_y = args.crop_size / heatmaps.shape[0]
    stride_x = args.crop_size / heatmaps.shape[1]
    crop_height = crop_box[3] - crop_box[1]
    crop_width = crop_box[2] - crop_box[0]
    keypoints = []
    for keypoint_index, name in enumerate(KEYPOINT_NAMES):
        flat_index = int(np.argmax(heatmaps[:, :, keypoint_index]))
        grid_y, grid_x = np.unravel_index(flat_index, heatmaps.shape[:2])
        score = float(heatmaps[grid_y, grid_x, keypoint_index])
        offset_x, offset_y = offsets[grid_y, grid_x, keypoint_index]
        network_x = (grid_x + 0.5) * stride_x + float(offset_x)
        network_y = (grid_y + 0.5) * stride_y + float(offset_y)
        image_x = crop_box[0] + network_x / args.crop_size * crop_width
        image_y = crop_box[1] + network_y / args.crop_size * crop_height
        keypoints.append(
            {
                "name": name,
                "x": float(image_x),
                "y": float(image_y),
                "score": score,
                "grid_xy": [int(grid_x), int(grid_y)],
                "locref_xy": [float(offset_x), float(offset_y)],
            }
        )

    scores = np.asarray([item["score"] for item in keypoints])
    summary = {
        "video": str(args.video),
        "segmentation_json": str(args.segmentation_json),
        "checkpoint_prefix": prefix,
        "frame": args.frame,
        "instance": args.instance,
        "crop_box_xyxy": crop_box,
        "network_size": [args.crop_size, args.crop_size],
        "heatmap_shape": list(heatmaps.shape),
        "effective_stride_xy": [stride_x, stride_y],
        "locref_stdev": args.locref_stdev,
        "locref_stdev_source": "DeepLabCut 2.x default; official SBeA pose_cfg.yaml is absent from the archive",
        "graph_input_tensor": input_tensor.name,
        "tensorflow": tf.__version__,
        "gpu_devices": [device.name for device in tf.config.list_physical_devices("GPU")],
        "score_mean": float(scores.mean()),
        "score_minimum": float(scores.min()),
        "keypoints": keypoints,
    }
    if not np.isfinite(scores).all() or not np.isfinite(locref).all():
        raise RuntimeError(f"Non-finite DLC output: {summary}")

    overlay = frame.copy()
    x1, y1, x2, y2 = crop_box
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 200, 255), 2)
    for index, point in enumerate(keypoints):
        color = (0, 255, 0) if point["score"] >= 0.5 else (0, 128, 255)
        center = (int(round(point["x"])), int(round(point["y"])))
        cv2.circle(overlay, center, 4, color, -1)
        cv2.putText(overlay, str(index + 1), center, cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    if not cv2.imwrite(str(args.output_dir / f"dlc_frame{args.frame}_instance{args.instance}.png"), overlay):
        raise RuntimeError("Cannot write DLC overlay")
    (args.output_dir / f"dlc_frame{args.frame}_instance{args.instance}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        args.output_dir / f"dlc_frame{args.frame}_instance{args.instance}.npz",
        heatmaps=heatmaps,
        locref=locref,
        keypoints=np.asarray([[item["x"], item["y"], item["score"]] for item in keypoints]),
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
