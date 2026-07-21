"""把 DeepLabCut 2.2 的绝对学习率计划转换为恢复训练所需的相对计划。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


def snapshot_iteration(prefix: Path) -> int:
    """从``snapshot-600000``形式的checkpoint prefix读取绝对训练步数。"""

    match = re.search(r"snapshot-(\d+)$", prefix.name)
    if match is None:
        raise ValueError(f"DLC checkpoint名称没有绝对步数: {prefix}")
    iteration = int(match.group(1))
    if iteration < 1:
        raise ValueError(f"DLC checkpoint步数必须为正: {prefix}")
    return iteration


def normalize_multi_step(value: Any) -> list[list[float | int]]:
    """严格验证DLC ``[[lr, end_iteration], ...]``计划。"""

    if not isinstance(value, list) or not value:
        raise ValueError("DLC multi_step必须是非空列表")
    normalized: list[list[float | int]] = []
    previous_end = 0
    for index, item in enumerate(value):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"DLC multi_step[{index}]必须是[lr, end_iteration]")
        learning_rate = float(item[0])
        end_iteration = int(item[1])
        if learning_rate <= 0 or end_iteration <= previous_end:
            raise ValueError(
                f"DLC multi_step[{index}]学习率必须为正且终点严格递增: {item}"
            )
        normalized.append([learning_rate, end_iteration])
        previous_end = end_iteration
    return normalized


def resume_relative_multi_step(
    value: Any, *, resume_iteration: int, requested_max_iteration: int
) -> tuple[list[list[float | int]], dict[str, Any]]:
    """按DLC 2.2的``it - start_iter``语义平移恢复训练计划。

    DLC 2.2恢复checkpoint后，内部学习率生成器收到的是从0重新开始的相对步数，且又把
    ``multi_step``最后一个终点加回``start_iter``。因此不能继续传完整绝对计划；必须删除
    已完成区间，并把剩余终点减去checkpoint的绝对步数。
    """

    schedule = normalize_multi_step(value)
    if resume_iteration < 1:
        raise ValueError("resume_iteration必须为正")
    if requested_max_iteration <= resume_iteration:
        raise ValueError("requested_max_iteration必须大于恢复步数")
    original_final = int(schedule[-1][1])
    effective_final = min(original_final, int(requested_max_iteration))
    if resume_iteration >= effective_final:
        raise ValueError(
            f"恢复步数{resume_iteration}已经达到有效终点{effective_final}"
        )

    relative: list[list[float | int]] = []
    for learning_rate, absolute_end in schedule:
        clipped_end = min(int(absolute_end), effective_final)
        if clipped_end <= resume_iteration:
            continue
        relative.append([float(learning_rate), clipped_end - resume_iteration])
        if clipped_end == effective_final:
            break
    if not relative or int(relative[-1][1]) + resume_iteration != effective_final:
        raise RuntimeError("无法构造覆盖到有效终点的DLC恢复学习率计划")
    provenance = {
        "scheduler_semantics": "deeplabcut_2_2_relative_iteration_after_resume",
        "resume_iteration": resume_iteration,
        "requested_max_iteration": int(requested_max_iteration),
        "original_final_iteration": original_final,
        "effective_final_iteration": effective_final,
        "original_multi_step": schedule,
        "effective_relative_multi_step": relative,
        "effective_absolute_multi_step": [
            [learning_rate, int(relative_end) + resume_iteration]
            for learning_rate, relative_end in relative
        ],
    }
    return relative, provenance

