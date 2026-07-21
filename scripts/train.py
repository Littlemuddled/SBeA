#!/usr/bin/env python3
"""独立训练工程命令行入口。"""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.runner import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
