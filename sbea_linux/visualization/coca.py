"""COCA合成数据的人类可读mask拼图和短视频。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .common import (
    assert_visual_files,
    bgr_color,
    contact_sheet,
    finish_video_writer,
    open_video_writer,
)


def overlay_coca_masks(frame: np.ndarray, masks: np.ndarray, label: str) -> np.ndarray:
    """叠加每只合成动物的可见mask和边界，便于发现粘贴边缘、空mask和遮挡错误。"""

    if masks.ndim != 3 or masks.shape[1:] != frame.shape[:2]:
        raise ValueError("COCA preview mask shape does not match frame")
    overlay = frame.copy()
    for animal, mask_value in enumerate(masks):
        mask = np.asarray(mask_value, dtype=bool)
        if not mask.any():
            raise RuntimeError(f"COCA preview animal {animal} has an empty visible mask")
        color = np.asarray(bgr_color(animal), dtype=np.float32)
        overlay[mask] = (0.58 * overlay[mask] + 0.42 * color).astype(np.uint8)
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, contours, -1, bgr_color(animal), 2)
    cv2.rectangle(overlay, (0, 0), (overlay.shape[1], 38), (0, 0, 0), -1)
    cv2.putText(
        overlay,
        label,
        (10, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return overlay


def save_coca_previews(
    output_root: Path,
    previews: dict[str, tuple[list[np.ndarray], np.ndarray]],
    *,
    fps: float = 12.0,
) -> list[Path]:
    """为三个split保存中间帧拼图，并把第一个train clip保存为可播放视频。"""

    required = ("train", "valid", "test")
    if any(split not in previews for split in required):
        raise RuntimeError(f"COCA previews do not cover train/valid/test: {sorted(previews)}")
    images, labels = [], []
    for split in required:
        frames, masks = previews[split]
        if not frames or masks.shape[0] != len(frames):
            raise RuntimeError(f"COCA {split} preview is empty or misaligned")
        middle = len(frames) // 2
        images.append(
            overlay_coca_masks(
                frames[middle], masks[middle], f"{split} | middle frame {middle}"
            )
        )
        labels.append(f"{split} | visible masks")
    montage = contact_sheet(images, labels, cell_width=640)
    montage_target = output_root / "coca_split_preview.jpg"
    montage_temporary = montage_target.with_name(montage_target.stem + ".tmp.jpg")
    if not cv2.imwrite(str(montage_temporary), montage):
        raise RuntimeError(f"Cannot write COCA preview montage: {montage_temporary}")
    if montage_temporary.stat().st_size == 0:
        raise RuntimeError(f"COCA preview montage is empty: {montage_temporary}")
    montage_temporary.replace(montage_target)

    train_frames, train_masks = previews["train"]
    height, width = train_frames[0].shape[:2]
    video_target = output_root / "coca_train_clip_preview.mp4"
    writer, video_temporary = open_video_writer(video_target, fps, (width, height))
    for index, (frame, masks) in enumerate(zip(train_frames, train_masks)):
        writer.write(overlay_coca_masks(frame, masks, f"train | frame {index}"))
    finish_video_writer(writer, video_temporary, video_target)
    outputs = [montage_target, video_target]
    assert_visual_files(outputs)
    return outputs

