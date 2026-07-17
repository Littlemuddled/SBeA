"""Faithful Python building blocks for the released BeA temporal decomposition."""

from __future__ import annotations

import numpy as np


def merge_pose_labels(labels: np.ndarray, maximum_segment_length: int) -> np.ndarray:
    """Match ``decompose_poses.m`` merge boundaries using zero-based indices."""
    labels = np.asarray(labels).reshape(-1)
    if labels.size == 0:
        raise ValueError("labels must not be empty")
    if maximum_segment_length < 1:
        raise ValueError("maximum_segment_length must be positive")
    starts = [0]
    for frame in range(1, labels.size + 1):
        at_end = frame == labels.size
        label_changed = not at_end and labels[frame] != labels[frame - 1]
        length_limit = frame - starts[-1] >= maximum_segment_length
        if at_end or length_limit or label_changed:
            starts.append(frame)
    return np.asarray(starts, dtype=np.int64)


def merge_batched_pose_labels(
    labels: np.ndarray, maximum_segment_length: int, batch_length: int
) -> np.ndarray:
    """Apply pose merging per batch and retain released duplicate join boundaries."""
    labels = np.asarray(labels).reshape(-1)
    if batch_length < 1 or labels.size % batch_length:
        raise ValueError("labels length must be divisible by a positive batch_length")
    boundaries = []
    for start in range(0, labels.size, batch_length):
        local = merge_pose_labels(
            labels[start : start + batch_length], maximum_segment_length
        )
        boundaries.append(local + start)
    return np.concatenate(boundaries)


def boundary_match(
    predicted: np.ndarray, expected: np.ndarray, tolerance: int = 0
) -> dict[str, float | int]:
    """One-to-one greedy boundary precision/recall within a frame tolerance."""
    predicted = np.asarray(predicted, dtype=np.int64).reshape(-1)
    expected = np.asarray(expected, dtype=np.int64).reshape(-1)
    used = np.zeros(expected.size, dtype=bool)
    matches = 0
    for boundary in predicted:
        distances = np.abs(expected - boundary)
        candidates = np.flatnonzero((distances <= tolerance) & ~used)
        if candidates.size:
            selected = candidates[np.argmin(distances[candidates])]
            used[selected] = True
            matches += 1
    precision = matches / predicted.size if predicted.size else 0.0
    recall = matches / expected.size if expected.size else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "matches": matches,
        "predicted_count": int(predicted.size),
        "expected_count": int(expected.size),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tolerance_frames": tolerance,
    }
