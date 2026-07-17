#!/usr/bin/env python3
"""SBeA Linux/Python 统一入口。

命令行文件不放业务逻辑；实际编排位于 ``sbea_linux.pipeline``。这样既保留
作者文档熟悉的运行命令，也能在 IDE 中按包结构阅读、测试和断点调试。
"""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.pipeline import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
