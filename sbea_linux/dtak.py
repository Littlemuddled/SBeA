"""Faithful NumPy port of SBeA's ACA DTAK forward dynamic program.

The recurrence follows ``dtakFordSlow.m``/``dtakFord.cpp`` from the release.
It maximizes an accumulated frame-similarity kernel and is not ordinary DTW.
"""

from __future__ import annotations

import numpy as np


def euclidean_frame_distance(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Port ``conDist.m`` for feature-by-frame matrices."""
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    if first.ndim != 2 or second.ndim != 2 or first.shape[0] != second.shape[0]:
        raise ValueError(f"Expected matching feature-by-frame matrices, got {first.shape}, {second.shape}")
    first_sq = np.sum(first * first, axis=0)
    second_sq = np.sum(second * second, axis=0)
    squared = first_sq[:, None] + second_sq[None, :] - 2.0 * first.T @ second
    # MATLAB's real(sqrt(DSq)) hides tiny negative round-off as zero in this use.
    return np.sqrt(np.maximum(squared, 0.0))


def gaussian_kernel(distance: np.ndarray, sigma: float) -> np.ndarray:
    """Port the Gaussian branch of ``conKnl.m`` used by SBeA DTAK."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    distance = np.asarray(distance, dtype=np.float64)
    return np.exp(-(distance**2) / (2.0 * sigma**2 + np.finfo(np.float64).eps))


def dtak_forward(
    kernel: np.ndarray,
    local_constraint: bool = False,
    first_weights: np.ndarray | None = None,
    second_weights: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Port ``dtakFord`` and return normalized similarity, path, cumulative kernel."""
    kernel = np.asarray(kernel, dtype=np.float64)
    if kernel.ndim != 2 or not kernel.size:
        raise ValueError(f"kernel must be a non-empty matrix, got {kernel.shape}")
    n_first, n_second = kernel.shape
    first_weights = (
        np.ones(n_first, dtype=np.float64)
        if first_weights is None
        else np.asarray(first_weights, dtype=np.float64).reshape(-1)
    )
    second_weights = (
        np.ones(n_second, dtype=np.float64)
        if second_weights is None
        else np.asarray(second_weights, dtype=np.float64).reshape(-1)
    )
    if first_weights.shape != (n_first,) or second_weights.shape != (n_second,):
        raise ValueError("Frame-weight lengths do not match kernel dimensions")
    if np.any(first_weights < 0) or np.any(second_weights < 0):
        raise ValueError("Frame weights must be non-negative")

    if local_constraint:
        path = np.full((n_first, n_second), -1, dtype=np.int8)
        cumulative = np.full((n_first, n_second), -1.0, dtype=np.float64)
    else:
        path = np.zeros((n_first, n_second), dtype=np.int8)
        cumulative = np.zeros((n_first, n_second), dtype=np.float64)

    for first_index in range(n_first):
        weight_first = first_weights[first_index]
        for second_index in range(n_second):
            weight_second = second_weights[second_index]
            similarity = kernel[first_index, second_index]
            if first_index == 0 and second_index == 0:
                cumulative[0, 0] = (weight_first + weight_second) * similarity
                path[0, 0] = 0
            elif not local_constraint and first_index == 0:
                cumulative[0, second_index] = (
                    cumulative[0, second_index - 1] + weight_second * similarity
                )
                path[0, second_index] = 1
            elif not local_constraint and second_index == 0:
                cumulative[first_index, 0] = (
                    cumulative[first_index - 1, 0] + weight_first * similarity
                )
                path[first_index, 0] = 2
            elif not local_constraint:
                candidates = np.asarray(
                    [
                        cumulative[first_index, second_index - 1] + weight_second * similarity,
                        cumulative[first_index - 1, second_index] + weight_first * similarity,
                        cumulative[first_index - 1, second_index - 1]
                        + (weight_first + weight_second) * similarity,
                    ]
                )
                best = int(np.argmax(candidates))
                cumulative[first_index, second_index] = candidates[best]
                path[first_index, second_index] = best + 1
            elif first_index == 0 or second_index == 0:
                continue
            elif first_index == 1 or second_index == 1:
                if path[first_index - 1, second_index - 1] >= 0:
                    cumulative[first_index, second_index] = (
                        cumulative[first_index - 1, second_index - 1]
                        + (weight_first + weight_second) * similarity
                    )
                    path[first_index, second_index] = 3
            else:
                previous_first_weight = first_weights[first_index - 1]
                previous_second_weight = second_weights[second_index - 1]
                candidates: list[tuple[float, int]] = []
                if path[first_index - 1, second_index - 1] >= 0:
                    candidates.append(
                        (
                            cumulative[first_index - 1, second_index - 1]
                            + (weight_first + weight_second) * similarity,
                            3,
                        )
                    )
                if path[first_index - 1, second_index - 2] >= 0:
                    candidates.append(
                        (
                            cumulative[first_index - 1, second_index - 2]
                            + (weight_first + previous_second_weight)
                            * kernel[first_index, second_index - 1]
                            + weight_second * similarity,
                            4,
                        )
                    )
                if path[first_index - 2, second_index - 1] >= 0:
                    candidates.append(
                        (
                            cumulative[first_index - 2, second_index - 1]
                            + (previous_first_weight + weight_second)
                            * kernel[first_index - 1, second_index]
                            + weight_first * similarity,
                            5,
                        )
                    )
                if candidates:
                    value, direction = max(candidates, key=lambda item: item[0])
                    cumulative[first_index, second_index] = value
                    path[first_index, second_index] = direction

    normalization = float(first_weights.sum() + second_weights.sum())
    if normalization <= 0:
        raise ValueError("Total frame weight must be positive")
    value = float(cumulative[-1, -1] / normalization)
    return value, path, cumulative


def dtak_similarity(
    first: np.ndarray,
    second: np.ndarray,
    sigma: float = 1.0,
    feature_rows: int = 2,
) -> float:
    """Run the exact SBeA sequence: first feature rows -> conDist -> Gaussian -> DTAK."""
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    if first.shape[0] < feature_rows or second.shape[0] < feature_rows:
        raise ValueError("Input has fewer feature rows than requested")
    distance = euclidean_frame_distance(first[:feature_rows], second[:feature_rows])
    kernel = gaussian_kernel(distance, sigma)
    value, _, _ = dtak_forward(kernel, local_constraint=False)
    return value
