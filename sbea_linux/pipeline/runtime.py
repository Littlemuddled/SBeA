"""流水线编排的通用运行时工具。

本模块只处理进程、原子文件和阶段输出契约，不包含任何视觉模型或行为算法。
把这些机械逻辑集中后，各 stage 函数更容易单独调试，也能避免重复实现检查。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from sbea_linux.config import ConfigurationError, PipelineConfig


def _resolve_project_root() -> Path:
    """解析官方源码仓库根目录。

    可编辑安装时包文件就在仓库内，可直接向上定位；wheel 安装时必须通过
    ``SBEA_CODE_ROOT`` 指向完整源码检出。这里只解析路径，不在 import 阶段
    报错，因而 ``sbea --help`` 和纯配置校验不依赖官方模型源码。
    """

    configured = os.environ.get("SBEA_CODE_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


PROJECT_ROOT = _resolve_project_root()


def validate_project_root() -> Path:
    """确认运行阶段所需的官方源码和 Python 辅助脚本均可见。"""

    required = (PROJECT_ROOT / "scripts", PROJECT_ROOT / "SBeA_tracker")
    missing = [path for path in required if not path.is_dir()]
    if missing:
        raise RuntimeError(
            "SBeA source checkout is unavailable. Set SBEA_CODE_ROOT to the repository "
            f"root; missing: {missing[0]}"
        )
    return PROJECT_ROOT


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    """原子写 JSON，任务被终止时不会把半文件误当成成功状态。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def checked_summary(path: Path, expected: dict[str, Any]) -> dict[str, Any]:
    """读取阶段摘要并严格核对关键维度，不允许缺失或空摘要。"""

    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Expected non-empty stage summary: {path}")
    summary = json.loads(path.read_text(encoding="utf-8"))
    for key, value in expected.items():
        if summary.get(key) != value:
            raise RuntimeError(
                f"Invalid {path}: {key}={summary.get(key)!r}, expected {value!r}"
            )
    return summary


def checked_output_files(root: Path, summary: dict[str, Any]) -> None:
    """核对 summary 声明的每个输出文件均真实存在且非空。"""

    output_files = summary.get("output_files")
    if not isinstance(output_files, list) or not output_files:
        raise RuntimeError(f"Summary does not declare output_files: {root}")
    for relative in output_files:
        path = root / str(relative)
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Expected non-empty stage output: {path}")


def run_command(
    command: list[str],
    log_path: Path,
    environment: dict[str, str] | None = None,
) -> None:
    """运行子阶段并把 stdout/stderr 完整保存到独立日志。

    ``check=True`` 是有意的：模型脚本非零退出必须立即上传播，不能生成一个
    表面成功的 status。日志首行保留完整命令，方便服务器上原样复现。
    """

    log_path.parent.mkdir(parents=True, exist_ok=True)
    child_environment = os.environ.copy()
    if environment is not None:
        child_environment.update(environment)
    # 长时间 GPU 训练重定向到文件时，CPython 默认采用块缓冲，可能数十分钟看不到
    # 进度。只改变 stdout 刷新方式，不改变随机种子、CUDA或模型计算。
    child_environment.setdefault("PYTHONUNBUFFERED", "1")
    with log_path.open("w", encoding="utf-8") as log:
        log.write("command=" + " ".join(command) + "\n")
        log.flush()
        subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            env=child_environment,
        )


def requested_frame_count(config: PipelineConfig) -> int | None:
    """把 YAML 的半开帧区间转换为本次需要处理的帧数。"""

    dataset = config.raw["dataset"]
    start = int(dataset.get("frame_start", 0))
    stop = dataset.get("frame_stop")
    if stop is None:
        return None
    stop = int(stop)
    if stop <= start:
        raise ConfigurationError("dataset.frame_stop must be greater than frame_start")
    return stop - start


def camera_start_frame(config: PipelineConfig, camera: dict[str, Any]) -> int:
    """计算某相机加入同步偏移后的真实视频起始帧。"""

    start = int(config.raw["dataset"].get("frame_start", 0)) + int(
        camera.get("sync_offset_frames", 0)
    )
    if start < 0:
        raise ConfigurationError(
            f"Effective start frame is negative for camera {camera['name']}: {start}"
        )
    return start


def configured_input_path(config: PipelineConfig, key: str, default: Path) -> Path:
    """返回显式外部中间产物，未配置时使用当前任务的标准 stage 路径。"""

    value = config.raw.get("inputs", {}).get(key)
    return default if value is None else Path(value)


PYTHON_EXECUTABLE = sys.executable
