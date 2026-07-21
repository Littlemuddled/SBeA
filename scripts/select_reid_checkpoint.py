#!/usr/bin/env python3
"""兼容入口；实现位于sbea_linux.evaluation.reid_custom_selection_cli。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sbea_linux.evaluation.reid_custom_selection_cli import main


if __name__ == "__main__":
    raise SystemExit(main())
