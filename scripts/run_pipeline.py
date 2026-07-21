#!/usr/bin/env python3
"""SBeA 端到端推理统一入口。

命令行文件不放业务逻辑；实际编排位于 ``sbea.pipeline``。这样既保留
简洁调用方式，也能在 IDE 中按包结构阅读、测试和断点调试。
"""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea.pipeline import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
