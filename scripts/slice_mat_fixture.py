#!/usr/bin/env python3
"""Copy selected MAT variables while truncating named frame-major arrays."""

from __future__ import annotations

import argparse
from pathlib import Path

from scipy.io import loadmat, savemat


def names(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--frame-variables", required=True)
    parser.add_argument("--copy-variables", default="")
    args = parser.parse_args()
    payload = loadmat(args.input)
    output = {}
    for name in names(args.frame_variables):
        if name not in payload or payload[name].shape[0] < args.frames:
            raise RuntimeError(f"Missing or short frame variable {name} in {args.input}")
        output[name] = payload[name][: args.frames]
    for name in names(args.copy_variables):
        if name not in payload:
            raise RuntimeError(f"Missing copied variable {name} in {args.input}")
        output[name] = payload[name]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    savemat(args.output, output, do_compression=True)
    print(f"output={args.output} frames={args.frames} variables={sorted(output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
