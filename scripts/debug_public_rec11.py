"""公开数据的 PyCharm 调试入口。

该入口保留在 ``scripts/``，确保 PyCharm 远程解释器同步到临时运行目录；正式
流水线仍使用 ``run_pipeline.py``，本文件只用于断点调试。
"""

from __future__ import annotations

from sbea.pipeline.runner import main


# 直接构造 argv，避免远程 Conda 调试器丢失 Script parameters。
DEBUG_ARGS = [
    "--config",
    "/home/wk_workspace/code/SBeA/configs/public_rec11.yaml",
    "--device",
    "cuda:0",
    "--stages",
    "preflight,sync_check",
]


if __name__ == "__main__":
    raise SystemExit(main(DEBUG_ARGS))
