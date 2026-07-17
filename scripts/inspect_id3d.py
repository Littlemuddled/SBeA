#!/usr/bin/env python3
"""Validate an official SBeA *-id3d.mat and render 3D skeleton samples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat


MOUSE_KEYPOINTS = [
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

MOUSE_EDGES = [
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 3),
    (3, 4),
    (3, 5),
    (4, 8),
    (5, 9),
    (3, 12),
    (12, 6),
    (12, 7),
    (6, 10),
    (7, 11),
    (12, 13),
    (13, 14),
    (14, 15),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("mat", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--visible-frames",
        type=int,
        default=None,
        help="Limit rendered sample indices to frames for which public video exists.",
    )
    return parser.parse_args()


def load_id3d(path: Path) -> tuple[np.ndarray, list[str]]:
    data = loadmat(path, squeeze_me=True, struct_as_record=False)
    if "coords3d" not in data or "name3d" not in data:
        raise KeyError("Expected coords3d and name3d variables")
    coords = np.asarray(data["coords3d"], dtype=np.float64)
    names_raw = np.atleast_1d(data["name3d"])
    names = [str(value).strip() for value in names_raw.tolist()]
    if coords.ndim != 2:
        raise ValueError(f"coords3d must be 2D, got {coords.shape}")
    if not names:
        raise ValueError("name3d is empty")
    if coords.shape[1] % (len(names) * 3) != 0:
        raise ValueError(
            f"Feature count {coords.shape[1]} is not divisible by animals*XYZ "
            f"({len(names)}*3)"
        )
    return coords, names


def as_animal_xyz(coords: np.ndarray, animal_count: int) -> np.ndarray:
    keypoints = coords.shape[1] // (animal_count * 3)
    block = keypoints * 3
    # Official id3d layout is [animal][keypoint][X, Y, Z].
    return np.stack(
        [
            coords[:, idx * block : (idx + 1) * block]
            .reshape(-1, keypoints, 3)
            .transpose(0, 2, 1)
            for idx in range(animal_count)
        ],
        axis=1,
    )


def equalize_3d(ax: object, points: np.ndarray) -> None:
    finite = points[np.isfinite(points).all(axis=-1)]
    if finite.size == 0:
        return
    low = finite.min(axis=0)
    high = finite.max(axis=0)
    center = (low + high) / 2
    radius = max(float((high - low).max()) / 2, 1.0)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    coords, names = load_id3d(args.mat)
    xyz = as_animal_xyz(coords, len(names))
    frames, animals, _, keypoints = xyz.shape
    nan_count = int(np.isnan(coords).sum())
    inf_count = int(np.isinf(coords).sum())
    finite = coords[np.isfinite(coords)]
    summary = {
        "source": str(args.mat.resolve()),
        "coords3d_shape": list(coords.shape),
        "dtype": str(coords.dtype),
        "frames": frames,
        "animals": animals,
        "animal_ids": names,
        "keypoints_per_animal": keypoints,
        "source_layout": "frame, animal, keypoint, xyz (animal blocks)",
        "normalized_layout": "frame, animal, xyz, keypoint",
        "nan_count": nan_count,
        "nan_ratio": nan_count / coords.size,
        "inf_count": inf_count,
        "finite_min": float(finite.min()) if finite.size else None,
        "finite_max": float(finite.max()) if finite.size else None,
        "per_animal_nan_ratio": {
            names[idx]: float(np.isnan(xyz[:, idx]).mean()) for idx in range(animals)
        },
    }
    summary_path = args.output_dir / "id3d_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    render_frames = frames
    if args.visible_frames is not None:
        if args.visible_frames <= 0:
            raise ValueError("--visible-frames must be positive")
        render_frames = min(render_frames, args.visible_frames)
    sample_indices = np.unique(np.linspace(0, render_frames - 1, 4, dtype=int))
    colors = plt.get_cmap("tab10")(np.arange(animals))
    edges = MOUSE_EDGES if keypoints == len(MOUSE_KEYPOINTS) else list(zip(range(keypoints - 1), range(1, keypoints)))
    figure = plt.figure(figsize=(5 * len(sample_indices), 5), constrained_layout=True)
    for panel, frame_idx in enumerate(sample_indices, start=1):
        ax = figure.add_subplot(1, len(sample_indices), panel, projection="3d")
        points_for_limits = []
        for animal_idx, animal_name in enumerate(names):
            points = xyz[frame_idx, animal_idx].T
            points_for_limits.append(points)
            valid = np.isfinite(points).all(axis=1)
            ax.scatter(
                points[valid, 0], points[valid, 1], points[valid, 2],
                color=colors[animal_idx], s=18, label=animal_name,
            )
            for left, right in edges:
                segment = points[[left, right]]
                if np.isfinite(segment).all():
                    ax.plot(segment[:, 0], segment[:, 1], segment[:, 2], color=colors[animal_idx], linewidth=1.5)
        equalize_3d(ax, np.concatenate(points_for_limits, axis=0))
        ax.set_title(f"frame {frame_idx}")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.legend(loc="upper right")
        ax.view_init(elev=25, azim=-60)
    figure.suptitle(f"SBeA id3d skeletons: {args.mat.name}")
    figure_path = args.output_dir / "id3d_skeleton_samples.png"
    figure.savefig(figure_path, dpi=160)
    plt.close(figure)

    print(json.dumps({**summary, "summary_path": str(summary_path), "figure_path": str(figure_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
