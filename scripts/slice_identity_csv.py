#!/usr/bin/env python3
"""Create a header-preserving identity CSV fixture."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, required=True)
    args = parser.parse_args()
    with args.input.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    if len(rows) < args.frames + 1:
        raise RuntimeError(f"Only {len(rows) - 1} rows in {args.input}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(rows[: args.frames + 1])
    print(f"output={args.output} frames={args.frames} columns={len(rows[0])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
