#!/usr/bin/env python3
"""流水线结果可视化入口。"""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea.cli.visualize import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
