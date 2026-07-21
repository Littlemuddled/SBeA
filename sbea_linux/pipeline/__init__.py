"""配置驱动、可断点续跑的 SBeA 流水线编排层。"""

from __future__ import annotations


def main(argv: list[str] | None = None) -> int:
    """延迟加载命令入口，避免导入包时提前加载所有 stage。"""

    from .runner import main as runner_main

    return runner_main(argv)

__all__ = ["main"]
