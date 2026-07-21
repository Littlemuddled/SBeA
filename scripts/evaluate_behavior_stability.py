#!/usr/bin/env python3
"""兼容入口：调用包内的行为稳定性CLI。"""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.evaluation.behavior_stability_cli import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
