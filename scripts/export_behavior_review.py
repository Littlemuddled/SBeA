#!/usr/bin/env python3
"""导出行为命名视频入口。"""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea.visualization.behavior_review import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
