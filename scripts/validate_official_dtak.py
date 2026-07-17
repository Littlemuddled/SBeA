#!/usr/bin/env python3
"""Validate the Python DTAK port against official SBeA precomputed values."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data-sample-cell", type=Path, required=True)
    parser.add_argument("--dist-mat", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-count", type=int, default=12)
    parser.add_argument("--sigma", type=float, default=1.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sys.path.insert(0, str(args.repo))
    from sbea_linux.dtak import dtak_similarity

    cells = loadmat(args.data_sample_cell, squeeze_me=False, struct_as_record=False)["data_sample_cell"]
    modules = [np.asarray(value, dtype=float) for value in cells[:, 0]]
    if len(modules) < args.sample_count:
        raise RuntimeError("Not enough behavior modules")
    with h5py.File(args.dist_mat, "r") as handle:
        official = handle["dist_mat_all"]
        raw_shape = list(official.shape)
        selected_module_indices = []
        selected_row_maxima = []
        for selected_column in range(args.sample_count):
            similarities_to_all = np.asarray(official[selected_column, :])
            selected_module_indices.append(int(np.argmax(similarities_to_all)))
            selected_row_maxima.append(float(similarities_to_all.max()))
        # HDF5 reverses MATLAB dimensions. Column c in MATLAB is official[c, :].
        pairs = []
        for first in range(args.sample_count):
            for selected_column, second in enumerate(selected_module_indices):
                computed = dtak_similarity(modules[first], modules[second], sigma=args.sigma)
                expected = float(official[selected_column, first])
                pairs.append(
                    {
                        "first": first,
                        "second": second,
                        "official_selected_column": selected_column,
                        "first_shape": list(modules[first].shape),
                        "second_shape": list(modules[second].shape),
                        "python": computed,
                        "official": expected,
                        "absolute_error": abs(computed - expected),
                    }
                )
    errors = np.asarray([item["absolute_error"] for item in pairs])
    summary = {
        "data_sample_shape": list(cells.shape),
        "dist_hdf5_shape": raw_shape,
        "sample_count": args.sample_count,
        "sigma": args.sigma,
        "selected_module_indices_inferred_from_unit_similarity": selected_module_indices,
        "selected_row_maximum_min": float(min(selected_row_maxima)),
        "selected_row_maximum_max": float(max(selected_row_maxima)),
        "selected_row_maxima_equal_one": int(np.isclose(selected_row_maxima, 1.0).sum()),
        "pair_count": len(pairs),
        "maximum_absolute_error": float(errors.max()),
        "mean_absolute_error": float(errors.mean()),
        "all_close_1e_12": bool(np.all(errors <= 1e-12)),
        "pairs": pairs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if not summary["all_close_1e_12"]:
        raise RuntimeError(json.dumps(summary, ensure_ascii=False))
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
