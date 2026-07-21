#!/usr/bin/env python3
"""兼容脚本入口：调用模块化PAIR-R24M论文纯度评价器。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.evaluation.pairr24m_purity_cli import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())

