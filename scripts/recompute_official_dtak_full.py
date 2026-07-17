#!/usr/bin/env python3
"""Recompute every official Fig. 4 DTAK feature and compare it elementwise."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data-sample-cell", type=Path, required=True)
    parser.add_argument("--official-dist-mat", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument("--comparison-chunk", type=int, default=256)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sys.path.insert(0, str(args.repo))
    from sbea_linux.dtak_numba import cross_dtak_similarity

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cells = loadmat(args.data_sample_cell, squeeze_me=False, struct_as_record=False)[
        "data_sample_cell"
    ]
    modules = [np.asarray(value, dtype=np.float64) for value in cells[:, 0]]

    with h5py.File(args.official_dist_mat, "r") as handle:
        official = handle["dist_mat_all"]
        if official.shape[1] != len(modules):
            raise RuntimeError(
                f"Official HDF5 orientation/shape mismatch: {official.shape} vs {len(modules)} modules"
            )
        # HDF5 presents the MATLAB (modules, references) matrix transposed.
        # Every reference has an exact unit self-similarity, so its source row is
        # recoverable without relying on NumPy's different randperm implementation.
        # The MATLAB v7.3 dataset is chunked (all references, four modules).
        # Reading one reference row at a time would decompress every chunk 2000
        # times, so load the 191 MiB matrix once in its HDF5 orientation.
        official_values = np.asarray(official)
        reference_indices = np.argmax(official_values, axis=1).astype(np.int64)
        maxima = official_values[np.arange(official.shape[0]), reference_indices]
        del official_values

    if not np.allclose(maxima, 1.0, rtol=0.0, atol=1e-12):
        raise RuntimeError("Could not recover every official reference from unit self-similarity")
    # Distinct sampled rows may contain identical sequences. In that case several
    # unit maxima legitimately resolve to the same equivalent source module; the
    # full elementwise comparison below is the authoritative validation.
    references = [modules[index] for index in reference_indices]

    started = time.perf_counter()
    computed = cross_dtak_similarity(modules, references, sigma=args.sigma)
    elapsed = time.perf_counter() - started
    expected_shape = (len(modules), len(references))
    if computed.shape != expected_shape or not np.isfinite(computed).all():
        raise RuntimeError(f"Invalid recomputed DTAK matrix: {computed.shape}")

    maximum_error = 0.0
    error_sum = 0.0
    compared = 0
    with h5py.File(args.official_dist_mat, "r") as handle:
        official = handle["dist_mat_all"]
        for start in range(0, len(modules), args.comparison_chunk):
            stop = min(start + args.comparison_chunk, len(modules))
            expected = np.asarray(official[:, start:stop]).T
            errors = np.abs(computed[start:stop] - expected)
            maximum_error = max(maximum_error, float(errors.max()))
            error_sum += float(errors.sum(dtype=np.float64))
            compared += errors.size

    output_matrix = args.output_dir / "dtak_similarity_full.npy"
    np.save(output_matrix, computed)
    np.save(args.output_dir / "official_reference_module_indices.npy", reference_indices)
    summary = {
        "source_module_count": len(modules),
        "reference_count": len(references),
        "shape": list(computed.shape),
        "sigma": args.sigma,
        "reference_recovery": "argmax unit self-similarity in each official reference column",
        "reference_indices_unique": int(len(np.unique(reference_indices))),
        "reference_maximum_min": float(maxima.min()),
        "reference_maximum_max": float(maxima.max()),
        "elapsed_seconds_including_numba_first_compile": elapsed,
        "element_count_compared": compared,
        "maximum_absolute_error": maximum_error,
        "mean_absolute_error": error_sum / compared,
        "all_close_1e_12": maximum_error <= 1e-12,
        "output_matrix": str(output_matrix),
    }
    summary_path = args.output_dir / "dtak_full_validation.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    if not summary["all_close_1e_12"]:
        raise RuntimeError("Full DTAK recomputation does not match the official matrix")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
