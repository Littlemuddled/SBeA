"""从带身份的三维轨迹构造多动物社会特征。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sbea.social_features import construct_social_features


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--id3d", type=Path, required=True, help="NPZ identity 3D archive")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fps", type=float, required=True)
    parser.add_argument("--animal-count", type=int, default=2)
    parser.add_argument("--keypoint-count", type=int, default=16)
    parser.add_argument("--center-keypoint", type=int, default=12, help="Zero-based back index")
    parser.add_argument("--scale-keypoint", type=int, default=13, help="Zero-based root-tail index")
    parser.add_argument("--target-length", type=float, default=25.0)
    parser.add_argument("--speed-smoothing-span", type=int, default=30)
    parser.add_argument(
        "--selection",
        default="1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,1,1,0,1,0,0,0,0,0,0",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """读取 NPZ 三维轨迹并输出可复验的 NPZ/JSON。"""

    args = parse_args(argv)
    if args.animal_count < 2:
        raise ValueError("Social feature construction requires at least two animals")
    with np.load(args.id3d, allow_pickle=False) as payload:
        if "coords3d" not in payload:
            raise KeyError(f"coords3d is absent from {args.id3d}")
        coords3d = np.asarray(payload["coords3d"], dtype=np.float64)
    if coords3d.ndim == 4:
        if coords3d.shape[1:] != (args.animal_count, args.keypoint_count, 3):
            raise ValueError(f"coords3d shape {coords3d.shape} does not match configured tensor")
    elif coords3d.ndim == 2:
        expected_width = args.animal_count * args.keypoint_count * 3
        if coords3d.shape[1] != expected_width:
            raise ValueError(f"coords3d shape {coords3d.shape} does not match width {expected_width}")
        coords3d = coords3d.reshape(coords3d.shape[0], args.animal_count, args.keypoint_count, 3)
    else:
        raise ValueError(f"coords3d must be 4D or flattened 2D, got {coords3d.shape}")
    trajectories_xyz = coords3d
    selection = np.asarray([int(value) for value in args.selection.split(",")], dtype=bool)
    result = construct_social_features(
        trajectories_xyz,
        fps=args.fps,
        selection=selection,
        center_keypoint=args.center_keypoint,
        scale_keypoint=args.scale_keypoint,
        target_length=args.target_length,
        speed_smoothing_span=args.speed_smoothing_span,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "social_features.npz", trajectories_xyz=trajectories_xyz, **result)
    summary = {
        "source": str(args.id3d),
        "frame_count": int(coords3d.shape[0]),
        "animal_count": args.animal_count,
        "keypoint_count": args.keypoint_count,
        "animal_pair_count": int(result["animal_pairs"].shape[0]),
        "animal_pairs_zero_based": result["animal_pairs"].tolist(),
        "social_feature_count": int(result["selseg"].shape[1]),
        "nan_count": int(sum(np.isnan(value).sum() for value in result.values())),
        "inf_count": int(sum(np.isinf(value).sum() for value in result.values())),
        "scale_factors": result["scale_factors"].tolist(),
        "output_files": ["social_features.npz"],
    }
    (args.output_dir / "social_features_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
