#!/usr/bin/env python3
"""使用 EfficientNet 预测多视角三维轨迹的动物身份。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from efficientnet_pytorch import EfficientNet
from PIL import Image
from torchvision import transforms as T

from sbea.reid import correct_identity_sequence, create_multiview_crop, load_segmentations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", type=Path, nargs="+", required=True)
    parser.add_argument("--segmentations", type=Path, nargs="+", required=True)
    parser.add_argument("--reconstruction-npz", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--animal-ids", required=True, help="Comma-separated IDs present in this video")
    parser.add_argument(
        "--class-names",
        help="Comma-separated checkpoint output names; defaults to lexical A1..A<num_classes>",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument(
        "--start-frames",
        help="Comma-separated source-video start frame for each camera",
    )
    parser.add_argument("--crop-dir", type=Path)
    parser.add_argument("--reference-csv", type=Path)
    parser.add_argument("--reference-id3d", type=Path)
    parser.add_argument("--output-stem", default="identity")
    parser.add_argument(
        "--reference-track-order",
        help="Reference CSV columns corresponding to reconstructed tracks, e.g. 1,0",
    )
    parser.add_argument(
        "--identity-correction",
        choices=("forward_fill", "per_frame_assignment", "temporal_viterbi"),
        default="forward_fill",
    )
    parser.add_argument("--temporal-motion-scale", type=float, default=50.0)
    parser.add_argument("--temporal-motion-weight", type=float, default=0.5)
    parser.add_argument("--temporal-switch-penalty", type=float, default=1.0)
    parser.add_argument("--temporal-max-states", type=int, default=120)
    parser.add_argument(
        "--temporal-state-mode", choices=("auto", "exact", "beam"), default="auto"
    )
    parser.add_argument("--temporal-beam-width", type=int, default=64)
    parser.add_argument("--temporal-candidate-states", type=int, default=256)
    parser.add_argument(
        "--coordinate-track-order",
        help=(
            "Reconstruction coordinate track used for each ReID track column, e.g. 1,0; "
            "defaults to identity order"
        ),
    )
    return parser.parse_args()


def write_identity_csv(path: Path, values: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(range(values.shape[1]))
        writer.writerows(values.tolist())


def load_reference(path: Path, frames: int, tracks: int) -> np.ndarray:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    values = np.asarray(rows[1 : frames + 1], dtype=object)
    if values.shape != (frames, tracks):
        raise RuntimeError(f"Reference identity shape {values.shape} != {(frames, tracks)}")
    return values


def main() -> int:
    args = parse_args()
    if len(args.videos) != len(args.segmentations):
        raise ValueError("--videos and --segmentations must have equal camera counts")
    animal_ids = [value.strip() for value in args.animal_ids.split(",") if value.strip()]
    if not animal_ids or len(set(animal_ids)) != len(animal_ids):
        raise ValueError("--animal-ids must be non-empty and unique")

    with np.load(args.reconstruction_npz) as payload:
        mapping = np.asarray(payload["selected_mapping"], dtype=np.int64)
        rotated_coords = np.asarray(payload["rotated_coords3d"], dtype=np.float64)
        keypoint_names = np.asarray(payload["keypoint_names"])
    if mapping.ndim != 3:
        raise RuntimeError(f"selected_mapping must be frame x camera x track, got {mapping.shape}")
    mapping_frames, camera_count, track_count = mapping.shape
    if camera_count != len(args.videos) or track_count != len(animal_ids):
        raise RuntimeError(
            f"Mapping shape {mapping.shape} conflicts with {len(args.videos)} cameras/"
            f"{len(animal_ids)} animal IDs"
        )
    if rotated_coords.shape[:2] != (mapping_frames, track_count) or rotated_coords.shape[-1] != 3:
        raise RuntimeError(
            f"rotated_coords3d shape {rotated_coords.shape} conflicts with mapping {mapping.shape}"
        )
    segmentations = [load_segmentations(path) for path in args.segmentations]
    captures = [cv2.VideoCapture(str(path)) for path in args.videos]
    if not all(capture.isOpened() for capture in captures):
        raise RuntimeError("At least one video could not be opened")
    start_frames = (
        [int(value) for value in args.start_frames.split(",")]
        if args.start_frames
        else [0] * camera_count
    )
    if len(start_frames) != camera_count or any(value < 0 for value in start_frames):
        raise RuntimeError(f"Invalid --start-frames for {camera_count} cameras: {start_frames}")
    video_frame_counts = [int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) for capture in captures]
    if any(start >= count for start, count in zip(start_frames, video_frame_counts)):
        raise RuntimeError(
            f"A start frame is outside its video: starts={start_frames}, counts={video_frame_counts}"
        )
    for capture, start in zip(captures, start_frames):
        capture.set(cv2.CAP_PROP_POS_FRAMES, start)
    frame_count = min(
        mapping_frames,
        *(len(items) for items in segmentations),
        *(count - start for count, start in zip(video_frame_counts, start_frames)),
    )
    if args.max_frames is not None:
        frame_count = min(frame_count, args.max_frames)
    if frame_count < 1:
        raise RuntimeError("No synchronized frames available")
    coordinate_track_order = (
        [int(value) for value in args.coordinate_track_order.split(",")]
        if args.coordinate_track_order
        else list(range(track_count))
    )
    if sorted(coordinate_track_order) != list(range(track_count)):
        raise RuntimeError(
            f"Invalid --coordinate-track-order for {track_count} tracks: "
            f"{coordinate_track_order}"
        )

    state = torch.load(args.checkpoint, map_location="cpu")
    if "state_dict" in state:
        state = state["state_dict"]
    num_classes = int(state["_fc.weight"].shape[0])
    class_names = (
        [value.strip() for value in args.class_names.split(",") if value.strip()]
        if args.class_names
        else sorted(f"A{index}" for index in range(1, num_classes + 1))
    )
    if len(class_names) != num_classes or len(set(class_names)) != num_classes:
        raise RuntimeError(
            f"Checkpoint has {num_classes} outputs but --class-names defines {class_names}"
        )
    missing = sorted(set(animal_ids) - set(class_names))
    if missing:
        raise RuntimeError(f"Configured animal IDs absent from checkpoint classes: {missing}")
    configured_classes = np.asarray([class_names.index(value) for value in animal_ids], dtype=int)
    model = EfficientNet.from_name("efficientnet-b4", num_classes=num_classes)
    load_result = model.load_state_dict(state, strict=True)
    device = torch.device(args.device)
    model.to(device).eval()
    preprocess = T.Compose(
        [T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    )
    probabilities = np.full((frame_count, track_count, num_classes), np.nan, dtype=np.float32)
    pending_tensors: list[torch.Tensor] = []
    pending_indices: list[tuple[int, int]] = []

    def flush() -> None:
        if not pending_tensors:
            return
        with torch.no_grad():
            values = model(torch.stack(pending_tensors).to(device)).softmax(dim=1).cpu().numpy()
        for row, (frame_index, track_index) in zip(values, pending_indices):
            probabilities[frame_index, track_index] = row
        pending_tensors.clear()
        pending_indices.clear()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for frame_index in range(frame_count):
        decoded = [capture.read() for capture in captures]
        if not all(ok for ok, _ in decoded):
            raise RuntimeError(f"Cannot read synchronized frame {frame_index}")
        frames = [frame for _, frame in decoded]
        for track_index in range(track_count):
            track_rles = []
            for camera_index in range(camera_count):
                instance = int(mapping[frame_index, camera_index, track_index])
                frame_rles = segmentations[camera_index][frame_index]
                if instance < 0 or instance >= len(frame_rles) or frame_rles[instance] is None:
                    raise RuntimeError(
                        f"Invalid mask index frame={frame_index} camera={camera_index} "
                        f"track={track_index}: {instance}/{len(frame_rles)}"
                    )
                track_rles.append([frame_rles[instance]])
            crop = create_multiview_crop(frames, track_rles, (224, 224))
            if args.crop_dir is not None:
                path = args.crop_dir / f"track-{track_index}" / f"frame-{frame_index:06d}.jpg"
                path.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(path), crop):
                    raise RuntimeError(f"Failed to write {path}")
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            pending_tensors.append(preprocess(Image.fromarray(rgb)))
            pending_indices.append((frame_index, track_index))
            if len(pending_tensors) >= args.batch_size:
                flush()
        if (frame_index + 1) % 100 == 0:
            print(f"identity_frames={frame_index + 1}/{frame_count}", flush=True)
    flush()
    for capture in captures:
        capture.release()
    if not np.isfinite(probabilities).all():
        raise RuntimeError("Identity inference produced non-finite probabilities")

    raw_classes = probabilities.argmax(axis=2)
    raw_ids = np.asarray(class_names, dtype=object)[raw_classes]
    restricted_ids = np.asarray(animal_ids, dtype=object)[
        probabilities[:, :, configured_classes].argmax(axis=2)
    ]
    (
        restricted_ids, corrected_ids, assignment_scores, temporal_diagnostics,
    ) = correct_identity_sequence(
        probabilities,
        configured_classes,
        animal_ids,
        method=args.identity_correction,
        track_positions=rotated_coords[:frame_count].mean(axis=2),
        temporal_motion_scale=args.temporal_motion_scale,
        temporal_motion_weight=args.temporal_motion_weight,
        temporal_switch_penalty=args.temporal_switch_penalty,
        temporal_max_states=args.temporal_max_states,
        temporal_state_mode=args.temporal_state_mode,
        temporal_beam_width=args.temporal_beam_width,
        temporal_candidate_states=args.temporal_candidate_states,
        return_diagnostics=True,
    )

    identity_coords = np.empty_like(rotated_coords[:frame_count])
    for frame_index in range(frame_count):
        for reid_track_index, identity in enumerate(corrected_ids[frame_index]):
            identity_index = animal_ids.index(str(identity))
            coordinate_track = coordinate_track_order[reid_track_index]
            identity_coords[frame_index, identity_index] = rotated_coords[
                frame_index, coordinate_track
            ]
    if not np.isfinite(identity_coords).all():
        raise RuntimeError("Identity-labelled 3D output contains non-finite values")
    identity_centers = identity_coords.mean(axis=2)
    identity_jumps = np.linalg.norm(np.diff(identity_centers, axis=0), axis=2)
    identity_jump_summary = (
        {
            "mean": float(identity_jumps.mean()),
            "p95": float(np.percentile(identity_jumps, 95)),
            "maximum": float(identity_jumps.max()),
            "sum": float(identity_jumps.sum()),
        }
        if identity_jumps.size
        else {"mean": 0.0, "p95": 0.0, "maximum": 0.0, "sum": 0.0}
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefixed_predid_name = f"{args.output_stem}-predid.csv"
    prefixed_corrpredid_name = f"{args.output_stem}-corrpredid.csv"
    write_identity_csv(args.output_dir / "predid.csv", restricted_ids)
    write_identity_csv(args.output_dir / "allclass-predid.csv", raw_ids)
    write_identity_csv(args.output_dir / "corrpredid.csv", corrected_ids)
    # 兼容文件便于旧脚本读取；带stem文件满足批量任务中可追溯、不会互相混淆的命名契约。
    write_identity_csv(args.output_dir / prefixed_predid_name, restricted_ids)
    write_identity_csv(args.output_dir / prefixed_corrpredid_name, corrected_ids)
    np.savez_compressed(
        args.output_dir / "identity_predictions.npz",
        probabilities=probabilities,
        raw_classes=raw_classes,
        raw_ids=raw_ids,
        restricted_independent_ids=restricted_ids,
        corrected_ids=corrected_ids,
        assignment_scores=assignment_scores,
        class_names=np.asarray(class_names),
        configured_animal_ids=np.asarray(animal_ids),
        identity_coords3d=identity_coords,
        keypoint_names=keypoint_names,
    )
    flat_identity = identity_coords.reshape(frame_count, -1)
    id3d_name = f"{args.output_stem}-id3d.npz"
    np.savez_compressed(
        args.output_dir / id3d_name,
        coords3d=identity_coords,
        coords3d_flat=flat_identity,
        name3d=np.asarray(animal_ids),
        keypoint_names=keypoint_names,
    )
    reference_comparison = None
    if args.reference_csv is not None:
        reference = load_reference(args.reference_csv, frame_count, track_count)
        if args.reference_track_order:
            order = [int(value) for value in args.reference_track_order.split(",")]
            if sorted(order) != list(range(track_count)):
                raise RuntimeError(f"Invalid --reference-track-order: {order}")
            reference = reference[:, order]
        reference_comparison = {
            "path": str(args.reference_csv),
            "element_accuracy": float(np.mean(corrected_ids == reference)),
            "frame_accuracy": float(np.mean(np.all(corrected_ids == reference, axis=1))),
            "mismatched_elements": int(np.count_nonzero(corrected_ids != reference)),
            "mismatched_frames": np.flatnonzero(
                np.any(corrected_ids != reference, axis=1)
            ).tolist(),
        }
    reference_id3d_comparison = None
    if args.reference_id3d is not None:
        with np.load(args.reference_id3d, allow_pickle=False) as reference_payload:
            reference = np.asarray(reference_payload["coords3d"][:frame_count], dtype=float)
            if reference.ndim == 4:
                reference = reference.reshape(frame_count, -1)
        if reference.shape != flat_identity.shape:
            raise RuntimeError(f"Reference id3d shape {reference.shape} != {flat_identity.shape}")
        delta = identity_coords - reference.reshape(identity_coords.shape)
        distances = np.linalg.norm(delta, axis=-1)
        reference_id3d_comparison = {
            "path": str(args.reference_id3d),
            "rmse_coordinate_units": float(np.sqrt(np.mean(delta**2))),
            "median_point_distance": float(np.median(distances)),
            "p95_point_distance": float(np.percentile(distances, 95)),
        }
    summary = {
        "frame_count": frame_count,
        "camera_count": camera_count,
        "track_count": track_count,
        "source_frame_starts": start_frames,
        "source_frame_stops": [start + frame_count for start in start_frames],
        "checkpoint": str(args.checkpoint),
        "load_result": str(load_result),
        "class_names": class_names,
        "animal_ids": animal_ids,
        "raw_id_counts": {
            value: int(np.count_nonzero(raw_ids == value)) for value in sorted(set(raw_ids.ravel()))
        },
        "corrected_id_counts": {
            value: int(np.count_nonzero(corrected_ids == value)) for value in animal_ids
        },
        "identity_correction": args.identity_correction,
        "temporal_parameters": {
            "motion_scale": args.temporal_motion_scale,
            "motion_weight": args.temporal_motion_weight,
            "switch_penalty": args.temporal_switch_penalty,
            "max_states": args.temporal_max_states,
            "state_mode": args.temporal_state_mode,
            "beam_width": args.temporal_beam_width,
            "candidate_states": args.temporal_candidate_states,
        } if args.identity_correction == "temporal_viterbi" else None,
        "temporal_diagnostics": temporal_diagnostics,
        "coordinate_track_order": coordinate_track_order,
        "restricted_independent_duplicate_frames": int(
            np.count_nonzero(
                [len(set(row.tolist())) != track_count for row in restricted_ids]
            )
        ),
        "corrected_assignment_switch_frames": int(
            np.count_nonzero(np.any(corrected_ids[1:] != corrected_ids[:-1], axis=1))
        ),
        "assignment_score_mean": float(assignment_scores.mean()),
        "assignment_score_min": float(assignment_scores.min()),
        "identity_center_jump": identity_jump_summary,
        "reference_comparison": reference_comparison,
        "reference_id3d_comparison": reference_id3d_comparison,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        "output_files": [
            "predid.csv",
            "allclass-predid.csv",
            "corrpredid.csv",
            prefixed_predid_name,
            prefixed_corrpredid_name,
            "identity_predictions.npz",
            id3d_name,
        ],
    }
    summary_path = args.output_dir / "identity_summary.json"
    temporary_summary = summary_path.with_suffix(".json.tmp")
    temporary_summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary_summary.replace(summary_path)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
