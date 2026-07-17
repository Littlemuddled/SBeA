#!/usr/bin/env python3
"""Validate Python social features against both directions of an official MAT v7.3 file."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.social_features import construct_social_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("social_struct", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def cell_arrays(handle: h5py.File, dataset: h5py.Dataset) -> list[np.ndarray]:
    return [np.asarray(handle[reference]) for reference in dataset[()].ravel()]


def maximum_error(actual: np.ndarray, expected: np.ndarray) -> float:
    if actual.shape != expected.shape:
        raise RuntimeError(f"Shape mismatch: {actual.shape} != {expected.shape}")
    return float(np.max(np.abs(actual - expected)))


def main() -> int:
    args = parse_args()
    reports = []
    for path in args.social_struct:
        with h5py.File(path, "r") as handle:
            sbea = handle["SBeA"]
            trajectories_block = [item.T for item in cell_arrays(handle, sbea["RawData/traj"])]
            frame_count, flat_size = trajectories_block[0].shape
            if len(trajectories_block) != 2 or flat_size % 3:
                raise RuntimeError(f"Unexpected trajectory contract in {path}")
            keypoint_count = flat_size // 3
            trajectories_xyz = np.empty((frame_count, 2, keypoint_count, 3), dtype=np.float64)
            for animal, trajectory in enumerate(trajectories_block):
                trajectories_xyz[:, animal, :, 0] = trajectory[:, :keypoint_count]
                trajectories_xyz[:, animal, :, 1] = trajectory[:, keypoint_count : 2 * keypoint_count]
                trajectories_xyz[:, animal, :, 2] = trajectory[:, 2 * keypoint_count :]

            selection = np.asarray(sbea["Param/selection"]).ravel().astype(bool)
            fps = float(np.asarray(sbea["DataInfo/fs"])[0, 0])
            target_length = float(np.asarray(sbea["Param/SDSize"])[0, 0])
            center_keypoint = int(np.asarray(sbea["Param/center_idx"])[0, 0]) - 1
            smoothing = int(np.asarray(sbea["Param/segpar/v_smo_win"])[0, 0])
            result = construct_social_features(
                trajectories_xyz,
                fps=fps,
                selection=selection,
                center_keypoint=center_keypoint,
                scale_keypoint=center_keypoint + 1,
                target_length=target_length,
                speed_smoothing_span=smoothing,
            )

            centered = [item.T for item in cell_arrays(handle, sbea["RawData/centered"])]
            speed = cell_arrays(handle, sbea["RawData/speed"])
            errors = {
                "centered_animal_0": maximum_error(
                    result["centered_xyz"][:, 0].reshape(frame_count, -1).T, centered[0]
                ),
                "centered_animal_1": maximum_error(
                    result["centered_xyz"][:, 1].reshape(frame_count, -1).T, centered[1]
                ),
                "speed_animal_0": maximum_error(result["speed"][:, 0], speed[0]),
                "speed_animal_1": maximum_error(result["speed"][:, 1], speed[1]),
                "dist_body": maximum_error(
                    result["dist_body"], np.asarray(sbea["RawData/dist_body"])
                ),
                "selseg": maximum_error(result["selseg"], np.asarray(sbea["RawData/selseg"])),
            }
            reports.append(
                {
                    "source": str(path),
                    "frame_count": frame_count,
                    "animal_count": 2,
                    "keypoint_count": keypoint_count,
                    "feature_count": int(result["selseg"].shape[1]),
                    "fps": fps,
                    "scale_factors": result["scale_factors"].tolist(),
                    "maximum_absolute_errors": errors,
                    "all_within_1e_10": all(value <= 1e-10 for value in errors.values()),
                }
            )
    payload = {"files": reports, "all_passed": all(item["all_within_1e_10"] for item in reports)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload))
    return 0 if payload["all_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
