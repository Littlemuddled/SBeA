#!/usr/bin/env python3
"""Small deterministic contract test for COCA geometry and visible masks."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.coca import synthesize_coca_clip


def main() -> int:
    height, width, length, animals = 160, 240, 9, 2
    frames, masks = [], np.zeros((length, animals, height, width), dtype=bool)
    for frame_index in range(length):
        frame = np.full((height, width, 3), 30, dtype=np.uint8)
        for animal, color in enumerate(((40, 180, 240), (220, 100, 40))):
            center = (55 + animal * 125, 65 + 20 * animal)
            cv2.ellipse(masks[frame_index, animal].view(np.uint8), center, (26, 15), 0, 0, 360, 1, -1)
            frame[masks[frame_index, animal]] = color
        frames.append(frame)
    clip = synthesize_coca_clip(frames, masks, np.full_like(frames[0], 30))
    assert clip.overlap_pixels.max() > 0
    assert np.all(clip.visible_masks.sum(axis=(2, 3)) > 0)
    assert np.all(clip.visible_masks <= clip.full_masks)
    union = clip.visible_masks.any(axis=1)
    assert np.all(clip.visible_masks.sum(axis=1)[union] == 1)
    replicated = synthesize_coca_clip(
        frames, masks[:, :1], np.full_like(frames[0], 30), target_animal_count=2
    )
    assert replicated.visible_masks.shape == (length, 2, height, width)
    assert np.all(replicated.visible_masks.sum(axis=(2, 3)) > 0)
    assert replicated.overlap_pixels.max() > 0
    print({"success": True, "max_overlap": int(clip.overlap_pixels.max()),
           "min_visible_pixels": int(clip.visible_masks.sum(axis=(2, 3)).min()),
           "single_source_target_animals": int(replicated.visible_masks.shape[1])})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
