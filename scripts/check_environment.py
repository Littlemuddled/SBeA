#!/usr/bin/env python3
"""环境检查命令行入口。"""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea.cli.check_environment import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
