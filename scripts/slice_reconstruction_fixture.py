#!/usr/bin/env python3
"""Slice an SBeA raw3d MAT file for a small forensic fixture."""

from __future__ import annotations

import argparse
from pathlib import Path

from scipy.io import loadmat, savemat


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, required=True)
    args = parser.parse_args()
    payload = loadmat(args.input)
    required = ("coords3d", "pair3d", "err3d")
    for name in required:
        if name not in payload or payload[name].shape[0] < args.frames:
            raise RuntimeError(f"Missing or short {name} in {args.input}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    savemat(
        args.output,
        {name: payload[name][: args.frames] for name in required},
        do_compression=True,
    )
    if args.output.stat().st_size == 0:
        raise RuntimeError(f"Empty output: {args.output}")
    print(f"output={args.output} frames={args.frames} bytes={args.output.stat().st_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
