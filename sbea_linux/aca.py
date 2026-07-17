"""Line-by-line Python primitives from the released ACA initialization MATLAB code."""

from __future__ import annotations

import numpy as np
from numba import njit, prange
from sklearn.cluster import KMeans

from sbea_linux.dtak import dtak_forward


@njit(cache=True)
def _con_prop_sim_slow(kernel: np.ndarray, maximum_width: int) -> np.ndarray:
    n = kernel.shape[0]
    propagated = np.zeros((n, n), dtype=np.float64)
    for i1 in range(n):
        for j1 in range(i1 + 1, n):
            for width in range(1, maximum_width + 1):
                i2 = i1 + width
                j2 = j1 + width
                if i2 < n and j2 < n:
                    value = min(kernel[i1, j1], kernel[i2, j2])
                    propagated[i1, j1] = max(propagated[i1, j1], value)
                    propagated[i2, j2] = max(propagated[i2, j2], value)
                    propagated[i1, j2] = max(propagated[i1, j2], value)
                    propagated[i2, j1] = max(propagated[i2, j1], value)
    upper = np.triu(propagated, 1)
    return upper + np.eye(n) + upper.T


def con_prop_sim(kernel: np.ndarray, maximum_width: int) -> np.ndarray:
    """Match ``conPropSimSlow.m`` including its final upper-triangle symmetrization."""
    kernel = np.asarray(kernel, dtype=np.float64)
    if kernel.ndim != 2 or kernel.shape[0] != kernel.shape[1] or kernel.shape[0] == 0:
        raise ValueError("kernel must be a non-empty square matrix")
    if maximum_width < 1:
        raise ValueError("maximum_width must be positive")
    return _con_prop_sim_slow(kernel, int(maximum_width))


def spectral_cluster(
    similarity: np.ndarray, cluster_count: int, repetitions: int, random_seed: int
) -> np.ndarray:
    """Match ``cluSc.m`` normalized spectral embedding followed by repeated k-means."""
    similarity = np.asarray(similarity, dtype=np.float64)
    degree = similarity.sum(axis=1)
    if np.any(degree <= 0):
        raise ValueError("similarity has a non-positive degree")
    inverse = 1.0 / np.sqrt(degree)
    normalized = inverse[:, None] * similarity * inverse[None, :]
    _, eigenvectors = np.linalg.eigh(normalized)
    embedding = eigenvectors[:, -cluster_count:]
    norms = np.linalg.norm(embedding, axis=1)
    norms[norms < np.finfo(np.float64).eps] = 1.0
    embedding /= norms[:, None]
    return KMeans(
        n_clusters=cluster_count,
        n_init=repetitions,
        random_state=random_seed,
    ).fit_predict(embedding)


def aca_back(
    cluster_count: int, optimal_start: np.ndarray, optimal_class: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-based translation of ``acaBackSlow.m``."""
    optimal_start = np.asarray(optimal_start, dtype=np.int64).reshape(-1)
    optimal_class = np.asarray(optimal_class, dtype=np.int64).reshape(-1)
    if optimal_start.shape != optimal_class.shape:
        raise ValueError("optimal arrays must have equal shapes")
    frame = optimal_start.size - 1
    starts_reverse = [optimal_start.size]
    labels_reverse = []
    while frame >= 0:
        start = int(optimal_start[frame])
        label = int(optimal_class[frame])
        if start < 0 or start > frame or not 0 <= label < cluster_count:
            raise RuntimeError(f"Invalid traceback at frame {frame}: start={start}, class={label}")
        starts_reverse.append(start)
        labels_reverse.append(label)
        frame = start - 1
    return (
        np.asarray(starts_reverse[::-1], dtype=np.int64),
        np.asarray(labels_reverse[::-1], dtype=np.int64),
    )


def merge_dp(
    frame_labels: np.ndarray,
    cluster_count: int,
    minimum_length: int,
    maximum_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Match released ``mergeDP.m``, including its written update condition."""
    frame_labels = np.asarray(frame_labels, dtype=np.int64).reshape(-1)
    if frame_labels.size == 0 or np.any((frame_labels < 0) | (frame_labels >= cluster_count)):
        raise ValueError("frame labels are empty or out of range")
    if not 1 <= minimum_length <= maximum_length:
        raise ValueError("Require 1 <= minimum_length <= maximum_length")
    n = frame_labels.size
    optimal_objective = np.full(n, -1.0, dtype=np.float64)
    optimal_start = np.full(n, -1, dtype=np.int64)
    optimal_class = np.full(n, -1, dtype=np.int64)
    for end in range(n):
        for width in range(1, min(maximum_length, end + 1) + 1):
            start = end - width + 1
            counts = np.bincount(frame_labels[start : end + 1], minlength=cluster_count)
            distances = width - counts
            selected_class = int(np.argmin(distances))
            selected_distance = float(distances[selected_class])
            predecessor_valid = start == 0 or optimal_start[start - 1] >= 0
            if width >= minimum_length and predecessor_valid:
                objective = (
                    selected_distance
                    if start == 0
                    else optimal_objective[start - 1] + selected_distance
                )
                # This is intentionally nMi < optObj(end), exactly as released.
                if minimum_length < optimal_objective[end] or optimal_objective[end] < 0:
                    optimal_objective[end] = objective
                    optimal_start[end] = start
                    optimal_class[end] = selected_class
    starts, segment_labels = aca_back(cluster_count, optimal_start, optimal_class)
    return starts, segment_labels, optimal_objective


def propagative_initialization(
    kernel: np.ndarray,
    cluster_count: int,
    minimum_length: int,
    maximum_length: int,
    kmeans_repetitions: int,
    random_seed: int,
) -> dict[str, np.ndarray]:
    propagated = con_prop_sim(kernel, maximum_length // 2)
    frame_labels = spectral_cluster(
        propagated, cluster_count, kmeans_repetitions, random_seed
    )
    starts, segment_labels, objective = merge_dp(
        frame_labels, cluster_count, minimum_length, maximum_length
    )
    used_random_fallback = len(np.unique(segment_labels)) != cluster_count
    random_attempts = 0
    if used_random_fallback:
        starts, segment_labels, random_attempts = random_initialization(
            kernel,
            cluster_count=cluster_count,
            minimum_length=minimum_length,
            maximum_length=maximum_length,
            kmeans_repetitions=kmeans_repetitions,
            random_seed=random_seed,
        )
    return {
        "propagated_similarity": propagated,
        "frame_labels": frame_labels,
        "starts": starts,
        "segment_labels": segment_labels,
        "objective": objective,
        "used_random_fallback": np.asarray(used_random_fallback),
        "random_attempts": np.asarray(random_attempts, dtype=np.int64),
    }


def segment_dtak_kernel_reference(kernel: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Slow NumPy reference for the segment-level ``dtaksFord`` T matrix."""
    kernel = np.asarray(kernel, dtype=np.float64)
    starts = np.asarray(starts, dtype=np.int64).reshape(-1)
    segment_count = starts.size - 1
    result = np.empty((segment_count, segment_count), dtype=np.float64)
    for first in range(segment_count):
        first_slice = slice(starts[first], starts[first + 1])
        for second in range(first, segment_count):
            second_slice = slice(starts[second], starts[second + 1])
            value, _, _ = dtak_forward(kernel[first_slice, second_slice])
            result[first, second] = value
            result[second, first] = value
    return result


@njit(cache=True)
def _segment_dtak_value(kernel: np.ndarray, first_start: int, first_stop: int,
                        second_start: int, second_stop: int) -> float:
    first_length = first_stop - first_start
    second_length = second_stop - second_start
    cumulative = np.empty((first_length, second_length), dtype=np.float64)
    for first in range(first_length):
        for second in range(second_length):
            similarity = kernel[first_start + first, second_start + second]
            if first == 0 and second == 0:
                cumulative[first, second] = 2.0 * similarity
            elif first == 0:
                cumulative[first, second] = cumulative[first, second - 1] + similarity
            elif second == 0:
                cumulative[first, second] = cumulative[first - 1, second] + similarity
            else:
                cumulative[first, second] = max(
                    cumulative[first, second - 1] + similarity,
                    cumulative[first - 1, second] + similarity,
                    cumulative[first - 1, second - 1] + 2.0 * similarity,
                )
    return cumulative[first_length - 1, second_length - 1] / (
        first_length + second_length
    )


@njit(cache=True, parallel=True)
def _segment_dtak_kernel_numba(kernel: np.ndarray, starts: np.ndarray) -> np.ndarray:
    segment_count = starts.size - 1
    result = np.empty((segment_count, segment_count), dtype=np.float64)
    for first in prange(segment_count):
        for second in range(first, segment_count):
            value = _segment_dtak_value(
                kernel,
                starts[first],
                starts[first + 1],
                starts[second],
                starts[second + 1],
            )
            result[first, second] = value
            result[second, first] = value
    return result


def _segment_dtak_kernel_torch(
    kernel: np.ndarray,
    starts: np.ndarray,
    device: str,
    batch_size: int = 65536,
) -> np.ndarray:
    """Run independent segment-pair DTAK recurrences in float64 on CUDA."""
    import torch

    torch_device = torch.device(device)
    if torch_device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(f"CUDA segment DTAK requested but unavailable: {device}")
    maximum_length = int(np.diff(starts).max())
    kernel_tensor = torch.as_tensor(kernel, dtype=torch.float64, device=torch_device)
    starts_tensor = torch.as_tensor(starts, dtype=torch.long, device=torch_device)
    lengths_tensor = torch.as_tensor(np.diff(starts), dtype=torch.long, device=torch_device)
    first_indices, second_indices = np.triu_indices(starts.size - 1)
    values = np.empty(first_indices.size, dtype=np.float64)
    offsets = torch.arange(maximum_length, dtype=torch.long, device=torch_device)
    for batch_start in range(0, first_indices.size, batch_size):
        batch_stop = min(batch_start + batch_size, first_indices.size)
        first = torch.as_tensor(
            first_indices[batch_start:batch_stop], dtype=torch.long, device=torch_device
        )
        second = torch.as_tensor(
            second_indices[batch_start:batch_stop], dtype=torch.long, device=torch_device
        )
        first_starts = starts_tensor[first]
        second_starts = starts_tensor[second]
        first_lengths = lengths_tensor[first]
        second_lengths = lengths_tensor[second]
        rows = torch.minimum(
            first_starts[:, None] + offsets[None, :],
            torch.full_like(first_starts[:, None] + offsets[None, :], kernel.shape[0] - 1),
        )
        columns = torch.minimum(
            second_starts[:, None] + offsets[None, :],
            torch.full_like(second_starts[:, None] + offsets[None, :], kernel.shape[0] - 1),
        )
        similarities = kernel_tensor[rows[:, :, None], columns[:, None, :]]
        cumulative = torch.empty_like(similarities)
        for first_offset in range(maximum_length):
            for second_offset in range(maximum_length):
                similarity = similarities[:, first_offset, second_offset]
                if first_offset == 0 and second_offset == 0:
                    cumulative[:, first_offset, second_offset] = 2.0 * similarity
                elif first_offset == 0:
                    cumulative[:, first_offset, second_offset] = (
                        cumulative[:, first_offset, second_offset - 1] + similarity
                    )
                elif second_offset == 0:
                    cumulative[:, first_offset, second_offset] = (
                        cumulative[:, first_offset - 1, second_offset] + similarity
                    )
                else:
                    cumulative[:, first_offset, second_offset] = torch.maximum(
                        torch.maximum(
                            cumulative[:, first_offset, second_offset - 1] + similarity,
                            cumulative[:, first_offset - 1, second_offset] + similarity,
                        ),
                        cumulative[:, first_offset - 1, second_offset - 1]
                        + 2.0 * similarity,
                    )
        batch = torch.arange(batch_stop - batch_start, device=torch_device)
        selected = cumulative[batch, first_lengths - 1, second_lengths - 1] / (
            first_lengths + second_lengths
        )
        values[batch_start:batch_stop] = selected.cpu().numpy()
    result = np.empty((starts.size - 1, starts.size - 1), dtype=np.float64)
    result[first_indices, second_indices] = values
    result[second_indices, first_indices] = values
    return result


def segment_dtak_kernel(
    kernel: np.ndarray, starts: np.ndarray, device: str = "cpu"
) -> np.ndarray:
    """Exact segment DTAK recurrence compiled with Numba for long recordings."""
    kernel = np.ascontiguousarray(np.asarray(kernel, dtype=np.float64))
    starts = np.ascontiguousarray(np.asarray(starts, dtype=np.int64).reshape(-1))
    if (
        kernel.ndim != 2
        or kernel.shape[0] != kernel.shape[1]
        or starts.size < 2
        or starts[0] != 0
        or starts[-1] != kernel.shape[0]
        or np.any(np.diff(starts) <= 0)
    ):
        raise ValueError("Invalid kernel or segment starts for segment DTAK")
    if device.startswith("cuda:"):
        return _segment_dtak_kernel_torch(kernel, starts, device)
    if device != "cpu":
        raise ValueError(f"Unsupported segment DTAK device: {device}")
    return _segment_dtak_kernel_numba(kernel, starts)


def random_initialization(
    kernel: np.ndarray,
    cluster_count: int,
    minimum_length: int,
    maximum_length: int,
    kmeans_repetitions: int,
    random_seed: int,
    maximum_attempts: int = 1000,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Match ``segIniR.m`` random segments, DTAK segment kernel, and spectral labels."""
    n = np.asarray(kernel).shape[0]
    rng = np.random.default_rng(random_seed)
    for attempt in range(1, maximum_attempts + 1):
        starts = [0]
        head = 0
        while head < n:
            length = int(np.floor(rng.random() * (maximum_length - minimum_length + 1)))
            length += minimum_length
            head += length
            starts.append(min(head, n))
        starts_array = np.asarray(starts, dtype=np.int64)
        lengths = np.diff(starts_array)
        if np.any(lengths < minimum_length) or np.any(lengths > maximum_length):
            continue
        segment_kernel = segment_dtak_kernel(kernel, starts_array)
        labels = spectral_cluster(
            segment_kernel,
            cluster_count=cluster_count,
            repetitions=kmeans_repetitions,
            random_seed=random_seed + attempt,
        )
        if len(np.unique(labels)) == cluster_count:
            return starts_array, labels, attempt
    raise RuntimeError(f"Random initialization did not fill all classes in {maximum_attempts} attempts")


def aca_forward_reference(
    kernel: np.ndarray,
    starts: np.ndarray,
    segment_labels: np.ndarray,
    segment_kernel: np.ndarray,
    cluster_count: int,
    maximum_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Translate the no-local-constraint branch of ``acaFordSlow.m``."""
    kernel = np.asarray(kernel, dtype=np.float64)
    starts = np.asarray(starts, dtype=np.int64).reshape(-1)
    segment_labels = np.asarray(segment_labels, dtype=np.int64).reshape(-1)
    n = kernel.shape[0]
    segment_count = starts.size - 1
    if segment_labels.size != segment_count or segment_kernel.shape != (
        segment_count,
        segment_count,
    ):
        raise ValueError("ACA segment inputs have inconsistent shapes")
    counts = np.bincount(segment_labels, minlength=cluster_count).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError("ACA cannot start with an empty class")
    segment_weights = np.diff(starts).astype(np.float64)

    class_kernel = np.zeros((cluster_count, cluster_count), dtype=np.float64)
    for first in range(segment_count):
        for second in range(segment_count):
            class_kernel[segment_labels[first], segment_labels[second]] += segment_kernel[
                first, second
            ]
    third_component = np.diag(class_kernel) / (counts * counts)

    cumulative = np.zeros((maximum_length, maximum_length, n), dtype=np.float64)
    optimal_start = np.full(n, -1, dtype=np.int64)
    optimal_class = np.full(n, -1, dtype=np.int64)
    optimal_objective = np.full(n, -1.0, dtype=np.float64)
    for end in range(n):
        end_bar = (end + 1) % maximum_length
        previous_end_bar = end % maximum_length
        candidate_weight = 0.0
        first_component_sum = 0.0
        for length in range(1, min(maximum_length, end + 1) + 1):
            begin = end - length + 1
            candidate_weight += 1.0
            first_component_sum += kernel[begin, begin]
            first_component = first_component_sum / candidate_weight
            second_component = np.zeros(cluster_count, dtype=np.float64)
            length_index = length - 1
            for segment in range(segment_count):
                segment_begin = int(starts[segment])
                segment_end = int(starts[segment + 1])
                for reference in range(segment_begin, segment_end):
                    similarity = kernel[end, reference]
                    if length == 1 and reference == segment_begin:
                        cumulative[length_index, end_bar, reference] = 2.0 * similarity
                    elif length == 1:
                        cumulative[length_index, end_bar, reference] = (
                            cumulative[length_index, end_bar, reference - 1] + similarity
                        )
                    elif reference == segment_begin:
                        cumulative[length_index, end_bar, reference] = (
                            cumulative[length_index - 1, previous_end_bar, reference]
                            + similarity
                        )
                    else:
                        cumulative[length_index, end_bar, reference] = max(
                            cumulative[length_index - 1, previous_end_bar, reference - 1]
                            + 2.0 * similarity,
                            cumulative[length_index, end_bar, reference - 1] + similarity,
                            cumulative[length_index - 1, previous_end_bar, reference] + similarity,
                        )
                second_component[segment_labels[segment]] += (
                    cumulative[length_index, end_bar, segment_end - 1]
                    / (candidate_weight + segment_weights[segment])
                )
            second_component = second_component * 2.0 / counts
            distances = first_component - second_component + third_component
            selected_class = int(np.argmin(distances))
            selected_distance = float(distances[selected_class])
            if begin == 0 or optimal_start[begin - 1] >= 0:
                objective = (
                    selected_distance
                    if begin == 0
                    else optimal_objective[begin - 1] + selected_distance
                )
                if objective < optimal_objective[end] or optimal_objective[end] < 0:
                    optimal_start[end] = begin
                    optimal_class[end] = selected_class
                    optimal_objective[end] = objective
    return optimal_start, optimal_class, optimal_objective


@njit(cache=True)
def _aca_forward_numba(
    kernel: np.ndarray,
    starts: np.ndarray,
    segment_labels: np.ndarray,
    segment_kernel: np.ndarray,
    cluster_count: int,
    maximum_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = kernel.shape[0]
    segment_count = starts.size - 1
    counts = np.zeros(cluster_count, dtype=np.float64)
    for segment in range(segment_count):
        counts[segment_labels[segment]] += 1.0
    segment_weights = np.empty(segment_count, dtype=np.float64)
    for segment in range(segment_count):
        segment_weights[segment] = starts[segment + 1] - starts[segment]

    class_kernel = np.zeros((cluster_count, cluster_count), dtype=np.float64)
    for first in range(segment_count):
        first_class = segment_labels[first]
        for second in range(segment_count):
            class_kernel[first_class, segment_labels[second]] += segment_kernel[first, second]
    third_component = np.empty(cluster_count, dtype=np.float64)
    for cluster in range(cluster_count):
        third_component[cluster] = class_kernel[cluster, cluster] / (
            counts[cluster] * counts[cluster]
        )

    cumulative = np.zeros((maximum_length, maximum_length, n), dtype=np.float64)
    optimal_start = np.full(n, -1, dtype=np.int64)
    optimal_class = np.full(n, -1, dtype=np.int64)
    optimal_objective = np.full(n, -1.0, dtype=np.float64)
    for end in range(n):
        end_bar = (end + 1) % maximum_length
        previous_end_bar = end % maximum_length
        candidate_weight = 0.0
        first_component_sum = 0.0
        length_limit = min(maximum_length, end + 1)
        for length in range(1, length_limit + 1):
            begin = end - length + 1
            candidate_weight += 1.0
            first_component_sum += kernel[begin, begin]
            first_component = first_component_sum / candidate_weight
            second_component = np.zeros(cluster_count, dtype=np.float64)
            length_index = length - 1
            for segment in range(segment_count):
                segment_begin = starts[segment]
                segment_end = starts[segment + 1]
                for reference in range(segment_begin, segment_end):
                    similarity = kernel[end, reference]
                    if length == 1 and reference == segment_begin:
                        cumulative[length_index, end_bar, reference] = 2.0 * similarity
                    elif length == 1:
                        cumulative[length_index, end_bar, reference] = (
                            cumulative[length_index, end_bar, reference - 1] + similarity
                        )
                    elif reference == segment_begin:
                        cumulative[length_index, end_bar, reference] = (
                            cumulative[length_index - 1, previous_end_bar, reference]
                            + similarity
                        )
                    else:
                        cumulative[length_index, end_bar, reference] = max(
                            cumulative[length_index - 1, previous_end_bar, reference - 1]
                            + 2.0 * similarity,
                            cumulative[length_index, end_bar, reference - 1] + similarity,
                            cumulative[length_index - 1, previous_end_bar, reference] + similarity,
                        )
                second_component[segment_labels[segment]] += (
                    cumulative[length_index, end_bar, segment_end - 1]
                    / (candidate_weight + segment_weights[segment])
                )
            selected_class = 0
            selected_distance = (
                first_component
                - second_component[0] * 2.0 / counts[0]
                + third_component[0]
            )
            for cluster in range(1, cluster_count):
                distance = (
                    first_component
                    - second_component[cluster] * 2.0 / counts[cluster]
                    + third_component[cluster]
                )
                if distance < selected_distance:
                    selected_distance = distance
                    selected_class = cluster
            if begin == 0 or optimal_start[begin - 1] >= 0:
                objective = (
                    selected_distance
                    if begin == 0
                    else optimal_objective[begin - 1] + selected_distance
                )
                if objective < optimal_objective[end] or optimal_objective[end] < 0:
                    optimal_start[end] = begin
                    optimal_class[end] = selected_class
                    optimal_objective[end] = objective
    return optimal_start, optimal_class, optimal_objective


def aca_forward(
    kernel: np.ndarray,
    starts: np.ndarray,
    segment_labels: np.ndarray,
    segment_kernel: np.ndarray,
    cluster_count: int,
    maximum_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact no-local-constraint ACA forward recurrence compiled with Numba."""
    kernel = np.ascontiguousarray(np.asarray(kernel, dtype=np.float64))
    starts = np.ascontiguousarray(np.asarray(starts, dtype=np.int64).reshape(-1))
    segment_labels = np.ascontiguousarray(
        np.asarray(segment_labels, dtype=np.int64).reshape(-1)
    )
    segment_kernel = np.ascontiguousarray(np.asarray(segment_kernel, dtype=np.float64))
    segment_count = starts.size - 1
    if (
        kernel.ndim != 2
        or kernel.shape[0] != kernel.shape[1]
        or starts.size < 2
        or starts[0] != 0
        or starts[-1] != kernel.shape[0]
        or np.any(np.diff(starts) <= 0)
        or segment_labels.size != segment_count
        or segment_kernel.shape != (segment_count, segment_count)
        or np.any(segment_labels < 0)
        or np.any(segment_labels >= cluster_count)
        or len(np.unique(segment_labels)) != cluster_count
        or maximum_length < 1
    ):
        raise ValueError("ACA segment inputs have inconsistent shapes or empty classes")
    return _aca_forward_numba(
        kernel, starts, segment_labels, segment_kernel, cluster_count, maximum_length
    )


def aligned_cluster_analysis(
    kernel: np.ndarray,
    starts: np.ndarray,
    segment_labels: np.ndarray,
    cluster_count: int,
    maximum_length: int,
    maximum_iterations: int = 30,
    segment_device: str = "cpu",
) -> dict[str, np.ndarray]:
    """Match one-level ``segAca`` iteration using the released slow recurrences."""
    starts = np.asarray(starts, dtype=np.int64).reshape(-1)
    segment_labels = np.asarray(segment_labels, dtype=np.int64).reshape(-1)
    objectives = []
    converged = False
    empty_class_stop = False
    for _ in range(maximum_iterations):
        segment_kernel = segment_dtak_kernel(kernel, starts, device=segment_device)
        optimal_start, optimal_class, optimal_objective = aca_forward(
            kernel,
            starts,
            segment_labels,
            segment_kernel,
            cluster_count,
            maximum_length,
        )
        new_starts, new_labels = aca_back(cluster_count, optimal_start, optimal_class)
        objectives.append(float(optimal_objective[-1]))
        if len(np.unique(new_labels)) != cluster_count:
            starts = new_starts
            segment_labels = new_labels
            empty_class_stop = True
            break
        if np.array_equal(new_starts, starts) and np.array_equal(new_labels, segment_labels):
            starts = new_starts
            segment_labels = new_labels
            converged = True
            break
        starts = new_starts
        segment_labels = new_labels
    return {
        "starts": starts,
        "segment_labels": segment_labels,
        "objectives": np.asarray(objectives, dtype=np.float64),
        "iterations": np.asarray(len(objectives), dtype=np.int64),
        "converged": np.asarray(converged),
        "empty_class_stop": np.asarray(empty_class_stop),
    }
