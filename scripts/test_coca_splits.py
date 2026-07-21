#!/usr/bin/env python3
"""Deterministic contract checks for formal COCA source split isolation."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.data_tools.coca_sources import split_indices


def main() -> int:
    first = split_indices(100, 0.1, 0.1, 42)
    second = split_indices(100, 0.1, 0.1, 42)
    assert first == second
    groups = {name: set(values) for name, values in first.items()}
    assert len(groups["train"]) == 80
    assert len(groups["valid"]) == 10
    assert len(groups["test"]) == 10
    assert not (groups["train"] & groups["valid"])
    assert not (groups["train"] & groups["test"])
    assert not (groups["valid"] & groups["test"])
    assert set.union(*groups.values()) == set(range(100))
    smoke = split_indices(1, 0.1, 0.1, 42)
    assert smoke == {"train": [0], "valid": [0], "test": [0]}
    try:
        split_indices(2, 0.1, 0.1, 42)
    except ValueError:
        pass
    else:
        raise AssertionError("Two clips cannot form three isolated splits")
    print({"success": True, "counts": {key: len(value) for key, value in first.items()}})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
