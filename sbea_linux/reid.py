"""Linux implementation of the released SBeA multi-view ReID preprocessing."""

from __future__ import annotations

import json
import itertools
import math
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_util
from scipy.optimize import linear_sum_assignment


def clahe_bgr(image: np.ndarray) -> np.ndarray:
    """Match ``create_id_dataset.hisEqulColor`` from the released extension."""
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    channels = list(cv2.split(ycrcb))
    channels[0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(channels[0])
    return cv2.cvtColor(cv2.merge(channels), cv2.COLOR_YCrCb2BGR)


def load_segmentations(path: Path) -> list[list[dict | None]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    annotations = payload.get("annotations")
    if not isinstance(annotations, list) or len(annotations) != 1:
        raise RuntimeError(f"Expected one annotation container in {path}")
    segmentations = annotations[0].get("segmentations")
    if not isinstance(segmentations, list) or not segmentations:
        raise RuntimeError(f"No segmentations in {path}")
    return segmentations


def union_mask(rles: list[dict | None]) -> np.ndarray:
    decoded = [mask_util.decode(rle).astype(bool) for rle in rles if rle is not None]
    decoded = [mask for mask in decoded if mask.any()]
    if not decoded:
        raise RuntimeError("Frame has no non-empty instance masks")
    return np.logical_or.reduce(decoded)


def crop_view(frame: np.ndarray, mask: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    if frame.shape[:2] != mask.shape:
        raise RuntimeError(f"Frame/mask shape mismatch: {frame.shape[:2]} vs {mask.shape}")
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise RuntimeError("Cannot crop an empty union mask")
    # Although the extension exposes ``hisEqulColor``, its released whole-body
    # worker does not call it: the reference JPGs use the raw BGR pixels.
    masked = np.where(mask[:, :, None], frame, 0).astype(np.uint8)
    # The released Cython code obtains max coordinates from np.where and uses
    # them directly as the exclusive NumPy slice endpoints.
    cropped = masked[int(ys.min()) : int(ys.max()), int(xs.min()) : int(xs.max())]
    if cropped.size == 0:
        raise RuntimeError("Degenerate identity crop")
    return cv2.resize(cropped, image_size, interpolation=cv2.INTER_LINEAR)


def create_multiview_crop(
    frames: list[np.ndarray], rles_by_camera: list[list[dict | None]], image_size: tuple[int, int]
) -> np.ndarray:
    if len(frames) != len(rles_by_camera) or not frames:
        raise ValueError("Camera frames and segmentation lists must have equal non-zero length")
    views = [
        crop_view(frame, union_mask(rles), image_size)
        for frame, rles in zip(frames, rles_by_camera)
    ]
    merged = np.concatenate(views, axis=1)
    return cv2.resize(merged, image_size, interpolation=cv2.INTER_LINEAR)


def _identity_state_emission(
    log_probabilities: np.ndarray, states: np.ndarray
) -> np.ndarray:
    tracks = np.arange(log_probabilities.shape[0])
    return log_probabilities[tracks[None, :], states].mean(axis=1)


def _hungarian_identity_state(cost: np.ndarray) -> np.ndarray:
    rows, columns = linear_sum_assignment(cost)
    if not np.array_equal(rows, np.arange(cost.shape[0])):
        raise RuntimeError(f"Unexpected identity assignment rows: {rows}")
    state = np.empty(cost.shape[0], dtype=np.int64)
    state[rows] = columns
    return state


def _beam_identity_candidates(
    log_probabilities: np.ndarray,
    previous_states: np.ndarray | None,
    previous_positions: np.ndarray | None,
    current_positions: np.ndarray | None,
    maximum_candidates: int,
) -> np.ndarray:
    """Build deterministic candidate permutations without enumerating N! states."""
    identity_count = log_probabilities.shape[0]
    seeds: list[np.ndarray] = [
        _hungarian_identity_state(-log_probabilities)
    ]
    if previous_states is not None:
        seeds.extend(np.asarray(state, dtype=np.int64) for state in previous_states)
        if previous_positions is None or current_positions is None:
            raise ValueError("Beam motion proposals require adjacent track positions")
        for previous_state in previous_states:
            previous_by_identity = previous_positions[np.argsort(previous_state)]
            motion_cost = np.linalg.norm(
                current_positions[:, None, :] - previous_by_identity[None, :, :], axis=2
            )
            seeds.append(_hungarian_identity_state(motion_cost))

    unique: dict[tuple[int, ...], np.ndarray] = {}
    for state in seeds:
        unique.setdefault(tuple(map(int, state)), np.asarray(state, dtype=np.int64))
    seed_keys = list(unique)
    for key in seed_keys:
        state = unique[key]
        for first in range(identity_count):
            for second in range(first + 1, identity_count):
                variant = state.copy()
                variant[first], variant[second] = variant[second], variant[first]
                unique.setdefault(tuple(map(int, variant)), variant)

    states = np.stack(list(unique.values()))
    emissions = _identity_state_emission(log_probabilities, states)
    if len(states) > maximum_candidates:
        # Always retain the current per-frame Hungarian optimum; rank the rest
        # by the same emission objective with stable deterministic tie handling.
        order = np.argsort(-emissions, kind="stable")
        best_key = tuple(map(int, seeds[0]))
        best_index = list(unique).index(best_key)
        selected = [best_index]
        selected.extend(
            int(index) for index in order
            if int(index) != best_index
        )
        states = states[np.asarray(selected[:maximum_candidates], dtype=np.int64)]
    return states


def _beam_temporal_identity_path(
    log_probabilities: np.ndarray,
    positions: np.ndarray,
    temporal_motion_scale: float,
    temporal_motion_weight: float,
    temporal_switch_penalty: float,
    beam_width: int,
    maximum_candidates: int,
) -> tuple[np.ndarray, dict[str, object]]:
    frame_count, track_count = log_probabilities.shape[:2]
    states = _beam_identity_candidates(
        log_probabilities[0], None, None, None, maximum_candidates
    )
    emission = _identity_state_emission(log_probabilities[0], states)
    keep = np.argsort(-emission, kind="stable")[:beam_width]
    states = states[keep]
    dynamic = emission[keep]
    states_by_frame = [states]
    backpointers_by_frame = [np.full(len(states), -1, dtype=np.int64)]
    candidate_counts = [int(len(states))]

    for frame_index in range(1, frame_count):
        candidates = _beam_identity_candidates(
            log_probabilities[frame_index],
            states,
            positions[frame_index - 1],
            positions[frame_index],
            maximum_candidates,
        )
        previous_by_identity = positions[frame_index - 1, np.argsort(states, axis=1)]
        current_by_identity = positions[frame_index, np.argsort(candidates, axis=1)]
        motion = np.linalg.norm(
            previous_by_identity[:, None, :, :]
            - current_by_identity[None, :, :, :],
            axis=3,
        ).mean(axis=2) / temporal_motion_scale
        switch_fraction = np.mean(
            states[:, None, :] != candidates[None, :, :], axis=2
        ).astype(np.float64)
        transition = (
            dynamic[:, None]
            - temporal_motion_weight * motion
            - temporal_switch_penalty * switch_fraction
        )
        best_previous = np.argmax(transition, axis=0)
        candidate_dynamic = (
            transition[best_previous, np.arange(len(candidates))]
            + _identity_state_emission(log_probabilities[frame_index], candidates)
        )
        keep = np.argsort(-candidate_dynamic, kind="stable")[:beam_width]
        states = candidates[keep]
        dynamic = candidate_dynamic[keep]
        states_by_frame.append(states)
        backpointers_by_frame.append(best_previous[keep])
        candidate_counts.append(int(len(candidates)))

    state_path = np.empty((frame_count, track_count), dtype=np.int64)
    state_index = int(np.argmax(dynamic))
    for frame_index in range(frame_count - 1, -1, -1):
        state_path[frame_index] = states_by_frame[frame_index][state_index]
        if frame_index:
            state_index = int(backpointers_by_frame[frame_index][state_index])
    diagnostics = {
        "beam_width": int(beam_width),
        "maximum_candidate_states": int(maximum_candidates),
        "retained_state_count": {
            "minimum": int(min(len(value) for value in states_by_frame)),
            "maximum": int(max(len(value) for value in states_by_frame)),
            "mean": float(np.mean([len(value) for value in states_by_frame])),
        },
        "candidate_state_count": {
            "minimum": int(min(candidate_counts)),
            "maximum": int(max(candidate_counts)),
            "mean": float(np.mean(candidate_counts)),
        },
    }
    return state_path, diagnostics


def correct_identity_sequence(
    probabilities: np.ndarray,
    configured_classes: np.ndarray,
    animal_ids: list[str],
    method: str = "official_forward_fill",
    track_positions: np.ndarray | None = None,
    temporal_motion_scale: float = 50.0,
    temporal_motion_weight: float = 1.0,
    temporal_switch_penalty: float = 0.0,
    temporal_max_states: int = 120,
    temporal_state_mode: str = "auto",
    temporal_beam_width: int = 64,
    temporal_candidate_states: int = 256,
    return_diagnostics: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[
    np.ndarray, np.ndarray, np.ndarray, dict[str, object] | None
]:
    """Enforce one identity per track using the released temporal correction rule."""
    restricted = np.asarray(probabilities[:, :, configured_classes], dtype=np.float64)
    frame_count, track_count, identity_count = restricted.shape
    if track_count != identity_count or identity_count != len(animal_ids):
        raise ValueError("Identity correction requires one configured identity per track")
    independent_indices = restricted.argmax(axis=2)
    independent_ids = np.asarray(animal_ids, dtype=object)[independent_indices]
    diagnostics: dict[str, object] | None = None
    if method == "temporal_viterbi":
        if track_positions is None:
            raise ValueError("temporal_viterbi requires frame x track x coordinate positions")
        positions = np.asarray(track_positions, dtype=np.float64)
        if positions.ndim != 3 or positions.shape[:2] != (frame_count, track_count):
            raise ValueError(
                f"track_positions shape {positions.shape} conflicts with "
                f"{(frame_count, track_count)}"
            )
        if not np.isfinite(positions).all():
            raise ValueError("track_positions contains non-finite values")
        if temporal_motion_scale <= 0 or temporal_motion_weight < 0:
            raise ValueError("Temporal motion scale must be positive and weight non-negative")
        if temporal_switch_penalty < 0 or temporal_max_states < 1:
            raise ValueError("Temporal switch penalty must be non-negative and max states positive")
        if temporal_state_mode not in {"auto", "exact", "beam"}:
            raise ValueError("Temporal state mode must be auto, exact, or beam")
        if temporal_beam_width < 1 or temporal_candidate_states < temporal_beam_width:
            raise ValueError(
                "Temporal beam width must be positive and not exceed candidate states"
            )
        state_count = math.factorial(identity_count)
        resolved_state_mode = (
            "exact"
            if temporal_state_mode == "auto" and state_count <= temporal_max_states
            else "beam"
            if temporal_state_mode == "auto"
            else temporal_state_mode
        )
        if resolved_state_mode == "exact" and state_count > temporal_max_states:
            raise ValueError(
                f"Exact temporal_viterbi needs {state_count} permutation states for "
                f"{identity_count} animals, exceeding temporal_max_states={temporal_max_states}"
            )
        log_probabilities = np.log(np.clip(restricted, 1e-12, 1.0))
        if resolved_state_mode == "exact":
            states = np.asarray(
                list(itertools.permutations(range(identity_count))), dtype=np.int64
            )
            inverse_states = np.argsort(states, axis=1)
            emission = np.empty((frame_count, state_count), dtype=np.float64)
            tracks = np.arange(track_count)
            for state_index, state in enumerate(states):
                emission[:, state_index] = log_probabilities[:, tracks, state].mean(axis=1)
            switch_fraction = np.mean(
                states[:, None, :] != states[None, :, :], axis=2
            ).astype(np.float64)
            dynamic = emission[0].copy()
            backpointers = np.empty((frame_count, state_count), dtype=np.int64)
            backpointers[0] = -1
            for frame_index in range(1, frame_count):
                previous_by_identity = positions[frame_index - 1, inverse_states]
                current_by_identity = positions[frame_index, inverse_states]
                motion = np.linalg.norm(
                    previous_by_identity[:, None, :, :]
                    - current_by_identity[None, :, :, :],
                    axis=3,
                ).mean(axis=2) / temporal_motion_scale
                transition = (
                    dynamic[:, None]
                    - temporal_motion_weight * motion
                    - temporal_switch_penalty * switch_fraction
                )
                backpointers[frame_index] = np.argmax(transition, axis=0)
                dynamic = (
                    transition[backpointers[frame_index], np.arange(state_count)]
                    + emission[frame_index]
                )
            state_path = np.empty(frame_count, dtype=np.int64)
            state_path[-1] = int(np.argmax(dynamic))
            for frame_index in range(frame_count - 1, 0, -1):
                state_path[frame_index - 1] = backpointers[
                    frame_index, state_path[frame_index]
                ]
            corrected_indices = states[state_path]
            mode_diagnostics: dict[str, object] = {
                "retained_state_count": {
                    "minimum": state_count,
                    "maximum": state_count,
                    "mean": float(state_count),
                },
                "candidate_state_count": {
                    "minimum": state_count,
                    "maximum": state_count,
                    "mean": float(state_count),
                },
            }
        else:
            corrected_indices, mode_diagnostics = _beam_temporal_identity_path(
                log_probabilities,
                positions,
                temporal_motion_scale,
                temporal_motion_weight,
                temporal_switch_penalty,
                temporal_beam_width,
                temporal_candidate_states,
            )
        diagnostics = {
            "state_mode_requested": temporal_state_mode,
            "state_mode_resolved": resolved_state_mode,
            "theoretical_permutation_state_count": state_count,
            "maximum_exact_states": temporal_max_states,
            **mode_diagnostics,
        }
        scores = restricted[
            np.arange(frame_count)[:, None],
            np.arange(track_count)[None, :],
            corrected_indices,
        ].mean(axis=1).astype(np.float32)
        corrected_ids = np.asarray(animal_ids, dtype=object)[corrected_indices]
        result = (independent_ids, corrected_ids, scores)
        return (*result, diagnostics) if return_diagnostics else result

    corrected_indices = np.empty((frame_count, track_count), dtype=np.int64)
    scores = np.empty(frame_count, dtype=np.float32)
    for frame_index in range(frame_count):
        unique = np.unique(independent_indices[frame_index]).size == identity_count
        if method == "official_forward_fill" and unique:
            assigned = independent_indices[frame_index]
        elif method == "official_forward_fill" and frame_index > 0:
            # Released corrpredid.csv is exactly reproduced by carrying forward
            # the previous bijection whenever the current independent IDs repeat.
            assigned = corrected_indices[frame_index - 1]
        elif method in {"official_forward_fill", "per_frame_assignment"}:
            rows, columns = linear_sum_assignment(
                -np.log(np.clip(restricted[frame_index], 1e-12, 1.0))
            )
            if not np.array_equal(rows, np.arange(track_count)):
                raise RuntimeError(f"Unexpected assignment rows at frame {frame_index}: {rows}")
            assigned = columns
        else:
            raise ValueError(f"Unknown identity correction method: {method}")
        corrected_indices[frame_index] = assigned
        scores[frame_index] = float(
            restricted[frame_index, np.arange(track_count), assigned].mean()
        )
    corrected_ids = np.asarray(animal_ids, dtype=object)[corrected_indices]
    result = (independent_ids, corrected_ids, scores)
    return (*result, diagnostics) if return_diagnostics else result
