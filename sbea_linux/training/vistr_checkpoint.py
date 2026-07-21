"""VisTR正式训练断点的历史和可恢复性契约（不依赖PyTorch导入）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any


REQUIRED_RESUME_KEYS = (
    "training_history",
    "training_elapsed_seconds",
    "training_provenance",
    "sampler_generator_state",
    "worker_generator_state",
    "python_random_state",
    "numpy_random_state",
    "torch_rng_state",
    "cuda_rng_state_all",
)


def validate_vistr_resume_metadata(checkpoint: dict[str, Any]) -> list[dict[str, Any]]:
    """拒绝缺少采样器/RNG状态的旧断点，防止恢复后悄悄重复首轮数据顺序。"""

    missing = [key for key in REQUIRED_RESUME_KEYS if key not in checkpoint]
    if missing:
        raise ValueError(f"VisTR resume checkpoint lacks exact-resume metadata: {missing}")
    epoch = checkpoint.get("epoch")
    if not isinstance(epoch, int) or epoch < 0:
        raise ValueError(f"Invalid VisTR checkpoint epoch: {epoch!r}")
    history = checkpoint["training_history"]
    if not isinstance(history, list) or len(history) != epoch + 1:
        raise ValueError(
            f"VisTR history length {len(history) if isinstance(history, list) else None} "
            f"does not match completed epoch {epoch}"
        )
    for index, record in enumerate(history):
        if not isinstance(record, dict) or record.get("epoch") != index:
            raise ValueError(f"VisTR history is not contiguous at index {index}")
    elapsed = checkpoint["training_elapsed_seconds"]
    if not isinstance(elapsed, (int, float)) or float(elapsed) < 0:
        raise ValueError("VisTR training_elapsed_seconds must be non-negative")
    if not isinstance(checkpoint["training_provenance"], dict):
        raise ValueError("VisTR training_provenance must be a mapping")
    return [dict(record) for record in history]


def append_vistr_history(
    history: list[dict[str, Any]], *, epoch: int, stats: dict[str, Any]
) -> list[dict[str, Any]]:
    """追加恰好下一轮的有限数值记录，禁止覆盖或跳号。"""

    if epoch != len(history):
        raise ValueError(f"Expected VisTR epoch {len(history)}, got {epoch}")
    record = {"epoch": epoch}
    for key, value in stats.items():
        parsed = float(value)
        if not (-float("inf") < parsed < float("inf")):
            raise ValueError(f"Non-finite VisTR training statistic: {key}={value!r}")
        record[str(key)] = parsed
    return [*history, record]


def vistr_epoch_checkpoint_name(epoch: int) -> str:
    """epoch参数为零基下标，文件名使用人类可读的已完成轮数。"""

    if epoch < 0:
        raise ValueError("VisTR epoch must be non-negative")
    return f"checkpoint_epoch_{epoch + 1:04d}.pth"


def listed_vistr_checkpoints(output_dir: Path) -> list[str]:
    return [path.name for path in sorted(output_dir.glob("checkpoint_epoch_*.pth"))]

