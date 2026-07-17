"""Numba acceleration for the already validated official DTAK recurrence."""

from __future__ import annotations

import numpy as np
from numba import njit, prange
from numba.typed import List


@njit(cache=True)
def dtak_similarity_numba(first: np.ndarray, second: np.ndarray, sigma: float = 1.0) -> float:
    n_first = first.shape[1]
    n_second = second.shape[1]
    cumulative = np.empty((n_first, n_second), dtype=np.float64)
    denominator = 2.0 * sigma * sigma + np.finfo(np.float64).eps
    for i in range(n_first):
        for j in range(n_second):
            squared = 0.0
            for feature in range(2):
                difference = first[feature, i] - second[feature, j]
                squared += difference * difference
            similarity = np.exp(-squared / denominator)
            if i == 0 and j == 0:
                cumulative[i, j] = 2.0 * similarity
            elif i == 0:
                cumulative[i, j] = cumulative[i, j - 1] + similarity
            elif j == 0:
                cumulative[i, j] = cumulative[i - 1, j] + similarity
            else:
                left = cumulative[i, j - 1] + similarity
                above = cumulative[i - 1, j] + similarity
                diagonal = cumulative[i - 1, j - 1] + 2.0 * similarity
                cumulative[i, j] = max(left, above, diagonal)
    return cumulative[-1, -1] / (n_first + n_second)


@njit(cache=True, parallel=True)
def _pairwise(modules: List, sigma: float) -> np.ndarray:
    count = len(modules)
    result = np.empty((count, count), dtype=np.float64)
    for first in prange(count):
        for second in range(first, count):
            value = dtak_similarity_numba(modules[first], modules[second], sigma)
            result[first, second] = value
            result[second, first] = value
    return result


@njit(cache=True, parallel=True)
def _cross(modules: List, references: List, sigma: float) -> np.ndarray:
    result = np.empty((len(modules), len(references)), dtype=np.float64)
    for first in prange(len(modules)):
        for second in range(len(references)):
            result[first, second] = dtak_similarity_numba(
                modules[first], references[second], sigma
            )
    return result


@njit(cache=True)
def _dtak_padded(
    first: np.ndarray,
    first_length: int,
    second: np.ndarray,
    second_length: int,
    sigma: float,
) -> float:
    cumulative = np.empty((first_length, second_length), dtype=np.float64)
    denominator = 2.0 * sigma * sigma + np.finfo(np.float64).eps
    for i in range(first_length):
        for j in range(second_length):
            dx = first[0, i] - second[0, j]
            dy = first[1, i] - second[1, j]
            similarity = np.exp(-(dx * dx + dy * dy) / denominator)
            if i == 0 and j == 0:
                cumulative[i, j] = 2.0 * similarity
            elif i == 0:
                cumulative[i, j] = cumulative[i, j - 1] + similarity
            elif j == 0:
                cumulative[i, j] = cumulative[i - 1, j] + similarity
            else:
                cumulative[i, j] = max(
                    cumulative[i, j - 1] + similarity,
                    cumulative[i - 1, j] + similarity,
                    cumulative[i - 1, j - 1] + 2.0 * similarity,
                )
    return cumulative[first_length - 1, second_length - 1] / (first_length + second_length)


@njit(cache=True, parallel=True)
def _cross_padded(
    modules: np.ndarray,
    module_lengths: np.ndarray,
    references: np.ndarray,
    reference_lengths: np.ndarray,
    sigma: float,
) -> np.ndarray:
    result = np.empty((modules.shape[0], references.shape[0]), dtype=np.float64)
    for first in prange(modules.shape[0]):
        for second in range(references.shape[0]):
            result[first, second] = _dtak_padded(
                modules[first],
                module_lengths[first],
                references[second],
                reference_lengths[second],
                sigma,
            )
    return result


def _as_typed_modules(modules: list[np.ndarray]) -> List:
    typed_modules = List()
    for module in modules:
        value = np.ascontiguousarray(np.asarray(module, dtype=np.float64)[:2])
        if value.ndim != 2 or value.shape[0] != 2 or value.shape[1] < 1:
            raise ValueError(f"Invalid behavior module shape: {value.shape}")
        typed_modules.append(value)
    return typed_modules


def _as_padded_modules(modules: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    if not modules:
        raise ValueError("DTAK module collection must be non-empty")
    values = []
    lengths = np.empty(len(modules), dtype=np.int64)
    for index, module in enumerate(modules):
        value = np.ascontiguousarray(np.asarray(module, dtype=np.float64)[:2])
        if value.ndim != 2 or value.shape[0] != 2 or value.shape[1] < 1:
            raise ValueError(f"Invalid behavior module shape: {value.shape}")
        values.append(value)
        lengths[index] = value.shape[1]
    padded = np.zeros((len(values), 2, int(lengths.max())), dtype=np.float64)
    for index, value in enumerate(values):
        padded[index, :, : value.shape[1]] = value
    return padded, lengths


def pairwise_dtak_similarity(modules: list[np.ndarray], sigma: float = 1.0) -> np.ndarray:
    return _pairwise(_as_typed_modules(modules), sigma)


def cross_dtak_similarity(
    modules: list[np.ndarray], references: list[np.ndarray], sigma: float = 1.0
) -> np.ndarray:
    """Compute the official DTAK similarity from every module to each reference."""
    if not modules or not references:
        raise ValueError("DTAK module and reference collections must be non-empty")
    module_data, module_lengths = _as_padded_modules(modules)
    reference_data, reference_lengths = _as_padded_modules(references)
    return _cross_padded(
        module_data, module_lengths, reference_data, reference_lengths, sigma
    )
