#!/usr/bin/env python3
"""用首次全量失败的真实公开clip验证COCA确定性轨迹拒绝采样。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.coca import (  # noqa: E402
    decode_sbea_segmentations,
    estimate_background,
    read_video_frames,
    synthesize_coca_clip,
)
from sbea_linux.data_tools.coca_sources import load_coca_source_manifest  # noqa: E402
from sbea_linux.visualization.coca import overlay_coca_masks  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--plan-index", type=int, default=25)
    parser.add_argument("--maximum-attempts", type=int, default=16)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sources, plans, resolved = load_coca_source_manifest(args.manifest)
    if not 0 <= args.plan_index < len(plans):
        raise ValueError("plan-index is outside the COCA plan")
    plan = plans[args.plan_index]
    source = sources[plan.source_index]
    frames = read_video_frames(source.video, plan.source_frame_start, plan.length)
    masks = decode_sbea_segmentations(
        source.segmentation_json, plan.mask_frame_start, plan.length
    )
    background = estimate_background(frames, masks)
    first_failure = None
    successful_clip = None
    successful_attempt = None
    for attempt in range(args.maximum_attempts):
        seed = plan.random_seed + attempt * 104729
        try:
            candidate = synthesize_coca_clip(
                frames,
                masks,
                background,
                rng=np.random.default_rng(seed),
                target_animal_count=resolved["animal_count"],
            )
        except RuntimeError as error:
            if "empty visible instance" not in str(error):
                raise
            if first_failure is None:
                first_failure = str(error)
            continue
        successful_clip = candidate
        successful_attempt = attempt + 1
        break
    if first_failure is None:
        raise AssertionError("The recorded public failure fixture no longer fails first trajectory")
    if successful_clip is None or successful_attempt is None:
        raise AssertionError("No valid COCA retry trajectory was found")
    if not np.all(successful_clip.visible_masks.sum(axis=(2, 3)) > 0):
        raise AssertionError("Retried COCA clip still has an empty visible mask")
    if not np.any(successful_clip.overlap_pixels > 0):
        raise AssertionError("Retried COCA clip has no synthetic occlusion")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    middle = plan.length // 2
    preview = overlay_coca_masks(
        successful_clip.frames[middle],
        successful_clip.visible_masks[middle],
        f"plan {args.plan_index} | accepted trajectory {successful_attempt}",
    )
    preview_path = args.output_dir / "accepted_trajectory_preview.jpg"
    if not cv2.imwrite(str(preview_path), preview) or preview_path.stat().st_size == 0:
        raise RuntimeError("Cannot write COCA trajectory retry preview")
    summary = {
        "success": True,
        "manifest": str(args.manifest.resolve()),
        "plan_index": args.plan_index,
        "source_name": plan.source_name,
        "source_frame_start": plan.source_frame_start,
        "mask_frame_start": plan.mask_frame_start,
        "frame_count": plan.length,
        "first_trajectory_rejected": first_failure,
        "accepted_trajectory_attempt": successful_attempt,
        "minimum_visible_mask_pixels": int(
            successful_clip.visible_masks.sum(axis=(2, 3)).min()
        ),
        "maximum_overlap_pixels": int(successful_clip.overlap_pixels.max()),
        "preview": str(preview_path),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
