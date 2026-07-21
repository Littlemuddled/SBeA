"""从 SBeA MATLAB 输出恢复的多动物社会特征构造。

输入轨迹统一为 ``帧×动物×关键点×xyz``。每只动物先以中心关键点平移并按全局中位骨长
缩放，再生成逐关键点速度、动物对身体距离和所选坐标差；多于两只动物时按字典序动物对
拼接，避免把二鼠维度硬编码进下游行为分解。
"""

from __future__ import annotations

import numpy as np


def matlab_smooth(values: np.ndarray, span: int) -> np.ndarray:
    """复现MATLAB ``smooth(x, span)`` 的移动平均与端点缩窗规则。"""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim < 1 or values.shape[0] == 0:
        raise ValueError("values must have a non-empty frame axis")
    if span < 1:
        raise ValueError("span must be positive")
    span = min(int(span), values.shape[0])
    if span % 2 == 0:
        span -= 1
    span = max(span, 1)
    half = (span - 1) // 2
    output = np.empty_like(values)
    for frame in range(values.shape[0]):
        radius = min(half, frame, values.shape[0] - frame - 1)
        output[frame] = values[frame - radius : frame + radius + 1].mean(axis=0)
    return output


def center_and_scale(
    trajectories_xyz: np.ndarray,
    center_keypoint: int,
    scale_keypoint: int,
    target_length: float,
) -> tuple[np.ndarray, np.ndarray]:
    """逐骨架中心化，并应用发布流程按动物计算的全局中位骨长缩放。"""
    trajectories_xyz = np.asarray(trajectories_xyz, dtype=np.float64)
    if trajectories_xyz.ndim != 4 or trajectories_xyz.shape[-1] != 3:
        raise ValueError("trajectories_xyz must be [frame, animal, keypoint, xyz]")
    keypoint_count = trajectories_xyz.shape[2]
    if not 0 <= center_keypoint < keypoint_count:
        raise ValueError("center_keypoint is out of range")
    if not 0 <= scale_keypoint < keypoint_count:
        raise ValueError("scale_keypoint is out of range")
    centered = trajectories_xyz - trajectories_xyz[:, :, center_keypoint : center_keypoint + 1]
    bone_lengths = np.linalg.norm(centered[:, :, scale_keypoint], axis=-1)
    medians = np.median(bone_lengths, axis=0)
    if not np.isfinite(medians).all() or np.any(medians <= 0):
        raise ValueError(f"Invalid median scale-bone lengths: {medians.tolist()}")
    scale_factors = float(target_length) / medians
    centered *= scale_factors[None, :, None, None]
    return centered, scale_factors


def construct_social_features(
    trajectories_xyz: np.ndarray,
    fps: float,
    selection: np.ndarray,
    center_keypoint: int = 12,
    scale_keypoint: int = 13,
    target_length: float = 25.0,
    speed_smoothing_span: int = 30,
) -> dict[str, np.ndarray]:
    """为每个无序动物对构造SBeA RawData社会特征。

    二鼠时与发布定义完全一致；多鼠时动物对特征按``(first, second)``字典序拼接，
    每只动物的速度仍保留独立动物轴，并返回``animal_pairs``供后续解释列布局。
    """
    trajectories_xyz = np.asarray(trajectories_xyz, dtype=np.float64)
    if trajectories_xyz.ndim != 4 or trajectories_xyz.shape[-1] != 3:
        raise ValueError("trajectories_xyz must be [frame, animal, keypoint, xyz]")
    animal_count = trajectories_xyz.shape[1]
    if animal_count < 2:
        raise ValueError("Social feature construction requires at least two animals")
    if trajectories_xyz.shape[0] < 1 or not np.isfinite(trajectories_xyz).all():
        raise ValueError("trajectories_xyz must contain finite frames")
    if fps <= 0:
        raise ValueError("fps must be positive")

    keypoint_count = trajectories_xyz.shape[2]
    selection = np.asarray(selection, dtype=bool).reshape(-1)
    if selection.size != keypoint_count * 3:
        raise ValueError("selection length must equal keypoint_count * 3")
    if int(selection.sum()) % 3:
        raise ValueError("selected coordinate count must be divisible by three")

    centered_xyz, scale_factors = center_and_scale(
        trajectories_xyz,
        center_keypoint=center_keypoint,
        scale_keypoint=scale_keypoint,
        target_length=target_length,
    )
    frame_count = trajectories_xyz.shape[0]
    displacement = np.diff(trajectories_xyz, axis=0)
    instantaneous_speed = np.linalg.norm(displacement, axis=-1) * float(fps)
    instantaneous_speed = np.concatenate(
        [
            np.zeros((1, animal_count, keypoint_count), dtype=np.float64),
            instantaneous_speed,
        ],
        axis=0,
    )
    speed = matlab_smooth(instantaneous_speed, speed_smoothing_span)
    animal_pairs = np.asarray(
        [
            (first, second)
            for first in range(animal_count)
            for second in range(first + 1, animal_count)
        ],
        dtype=np.int64,
    )
    dist_body = np.concatenate(
        [
            np.linalg.norm(
                trajectories_xyz[:, first] - trajectories_xyz[:, second], axis=-1
            )
            for first, second in animal_pairs
        ],
        axis=1,
    )

    flattened = centered_xyz.reshape(frame_count, animal_count, keypoint_count * 3)
    pair_segments = []
    for first, second in animal_pairs:
        selected_difference = (
            flattened[:, first, selection] - flattened[:, second, selection]
        )
        selected_difference = selected_difference.reshape(frame_count, -1, 3)
        pair_segments.append(np.linalg.norm(selected_difference, axis=-1))
    selseg = np.concatenate(pair_segments, axis=1)
    return {
        "centered_xyz": centered_xyz,
        "scale_factors": scale_factors,
        "speed": speed,
        "dist_body": dist_body,
        "selseg": selseg,
        "selection": selection.astype(np.uint8),
        "animal_pairs": animal_pairs,
    }
