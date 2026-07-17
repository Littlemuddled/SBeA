#!/usr/bin/env python3
"""Verify bounded multi-animal matching against the exhaustive baseline."""

from __future__ import annotations

import itertools
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.calibration import MultiCameraCalibration
from sbea_linux.config import ConfigurationError, load_config
from scripts.reconstruct_official_30s import (
    resolve_cross_view_matching_mode,
    select_cross_view_mapping,
)


def project(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    homogeneous = np.c_[points, np.ones(points.shape[0])]
    pixels = homogeneous @ matrix.T
    return pixels[:, :2] / pixels[:, 2:3]


def main() -> int:
    animal_count, keypoint_count, camera_count = 3, 5, 4
    intrinsic = np.asarray(
        [[260.0, 0.0, 160.0], [0.0, 260.0, 120.0], [0.0, 0.0, 1.0]]
    )
    translations = np.asarray(
        [[0.0, 0.0, 0.0], [-130.0, 0.0, 0.0], [0.0, -110.0, 0.0], [-90.0, -80.0, 0.0]]
    )
    projection = np.stack(
        [intrinsic @ np.c_[np.eye(3), translation] for translation in translations]
    )
    calibration = MultiCameraCalibration(
        projection=projection,
        source_format="deterministic-test",
        use_distortion=False,
    )
    offsets = np.asarray(
        [[0.0, 0.0, 20.0], [0.0, 8.0, 45.0], [-12.0, 5.0, 0.0],
         [12.0, 5.0, 0.0], [0.0, -18.0, 0.0]]
    )
    centers = np.asarray([[-70.0, -25.0, 800.0], [0.0, 20.0, 820.0], [75.0, -5.0, 790.0]])
    world = centers[:, None] + offsets[None]
    instance_identity_order = np.asarray(
        [[0, 1, 2], [2, 0, 1], [1, 2, 0], [2, 1, 0]], dtype=np.int64
    )
    points = np.empty((camera_count, animal_count, keypoint_count, 3), dtype=np.float64)
    for camera in range(camera_count):
        by_identity = project(world.reshape(-1, 3), projection[camera]).reshape(
            animal_count, keypoint_count, 2
        )
        points[camera, ..., :2] = by_identity[instance_identity_order[camera]]
        points[camera, ..., 2] = 0.99
    permutations = list(itertools.permutations(range(animal_count)))
    exhaustive_mappings = np.stack(
        [
            np.asarray(((0, 1, 2),) + values, dtype=np.int16)
            for values in itertools.product(permutations, repeat=camera_count - 1)
        ]
    )
    exhaustive = select_cross_view_mapping(
        points, points, calibration, permutations, 0.5, "exhaustive",
        exhaustive_mappings, beam_width=1, minimum_cameras_before_prune=3,
    )
    beam = select_cross_view_mapping(
        points, points, calibration, permutations, 0.5, "beam", None,
        beam_width=1, minimum_cameras_before_prune=3,
    )
    expected_mapping = np.stack(
        [np.argsort(order) for order in instance_identity_order]
    )
    if not np.array_equal(exhaustive[3], expected_mapping):
        raise AssertionError(f"Exhaustive mapping mismatch: {exhaustive[3]}")
    if not np.array_equal(beam[3], expected_mapping):
        raise AssertionError(f"Beam mapping mismatch: {beam[3]}")
    coordinate_error = float(np.max(np.abs(exhaustive[1] - beam[1])))
    residual_error = float(np.nanmax(np.abs(exhaustive[2] - beam[2])))
    exhaustive_count = len(exhaustive_mappings)
    beam_evaluated_count = int(beam[5])
    if coordinate_error > 1e-10 or residual_error > 1e-10:
        raise AssertionError((coordinate_error, residual_error))
    if beam_evaluated_count >= exhaustive_count:
        raise AssertionError((beam_evaluated_count, exhaustive_count))
    if resolve_cross_view_matching_mode("auto", exhaustive_count, 100, False) != "beam":
        raise AssertionError("auto did not select beam above the limit")
    if resolve_cross_view_matching_mode("auto", exhaustive_count, 1000, False) != "exhaustive":
        raise AssertionError("auto did not retain exhaustive below the limit")
    try:
        resolve_cross_view_matching_mode("exhaustive", exhaustive_count, 100, False)
    except RuntimeError:
        unsafe_rejected = True
    else:
        unsafe_rejected = False
    if not unsafe_rejected:
        raise AssertionError("Unsafe exhaustive matching was not rejected")

    with tempfile.TemporaryDirectory(prefix="sbea-matching-config-") as temporary:
        temporary_root = Path(temporary).resolve()
        template = yaml.safe_load(
            (ROOT / "configs" / "custom_dataset.example.yaml").read_text(encoding="utf-8")
        )
        template["project"]["output_dir"] = str(temporary_root / "output")
        template["project"]["cache_dir"] = str(temporary_root / "cache")
        template["dataset"]["cameras"] = template["dataset"]["cameras"][:3]
        template["dataset"]["animal_count"] = 5
        template["dataset"]["animal_ids"] = [f"mouse_{index}" for index in range(5)]
        template["dataset"]["sync_diagnostics"]["reference_camera"] = "top"
        template["calibration"]["path"] = str(temporary_root / "calibration.yaml")
        template["identity"]["class_names"] = template["dataset"]["animal_ids"]
        template["identity"]["coordinate_track_order"] = list(range(5))
        template["identity"]["temporal_max_states"] = 120
        template["models"]["segmentation"]["checkpoint"] = str(temporary_root / "seg.pth")
        template["models"]["pose"]["checkpoint_prefix"] = str(temporary_root / "pose")
        template["models"]["identity"]["checkpoint"] = str(temporary_root / "id.pth")
        for index, camera in enumerate(template["dataset"]["cameras"]):
            camera["video"] = str(temporary_root / f"camera_{index}.avi")
        inference = template["inference"]
        inference["cross_view_matching_mode"] = "auto"
        inference["cross_view_matching_max_exhaustive_candidates"] = 100
        inference["cross_view_matching_beam_width"] = 16
        inference["cross_view_matching_min_cameras_before_prune"] = 3
        config_path = temporary_root / "unsafe_three_camera.yaml"
        config_path.write_text(yaml.safe_dump(template, sort_keys=False), encoding="utf-8")
        try:
            load_config(config_path, check_inputs=False)
        except ConfigurationError as error:
            no_effective_prune_rejected = "cannot prune before the final" in str(error)
        else:
            no_effective_prune_rejected = False
        if not no_effective_prune_rejected:
            raise AssertionError("Ineffective three-camera beam configuration was not rejected")
        template["inference"]["cross_view_matching_min_cameras_before_prune"] = 2
        config_path.write_text(yaml.safe_dump(template, sort_keys=False), encoding="utf-8")
        load_config(config_path, check_inputs=False)
    print(
        json.dumps(
            {
                "success": True,
                "camera_count": camera_count,
                "animal_count": animal_count,
                "keypoint_count": keypoint_count,
                "exhaustive_candidate_count": exhaustive_count,
                "beam_final_candidate_count": int(beam[4].size),
                "beam_evaluated_candidate_count": beam_evaluated_count,
                "candidate_reduction_factor": exhaustive_count / beam_evaluated_count,
                "maximum_coordinate_difference": coordinate_error,
                "maximum_residual_difference": residual_error,
                "unsafe_exhaustive_rejected": unsafe_rejected,
                "ineffective_three_camera_beam_rejected": no_effective_prune_rejected,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
