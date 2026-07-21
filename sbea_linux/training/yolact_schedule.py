"""不依赖PyTorch的YOLACT官方学习率调度。"""

from __future__ import annotations


def scheduled_learning_rate(
    *,
    iteration: int,
    base_learning_rate: float,
    warmup_initial_learning_rate: float,
    warmup_until: int,
    learning_rate_steps: tuple[int, ...],
    gamma: float,
) -> float:
    """复现作者``train.py``按全局iteration计算的warmup和阶梯学习率。"""

    if iteration < 0 or warmup_until < 0:
        raise ValueError("iteration和warmup_until不能为负")
    if base_learning_rate <= 0 or warmup_initial_learning_rate <= 0 or gamma <= 0:
        raise ValueError("学习率和gamma必须为正数")
    if tuple(sorted(learning_rate_steps)) != learning_rate_steps or any(
        value < 0 for value in learning_rate_steps
    ):
        raise ValueError("learning_rate_steps必须是非负升序序列")
    # 官方实现包含warmup_until这一点；该点恰好等于base learning rate。
    if warmup_until > 0 and iteration <= warmup_until:
        fraction = iteration / warmup_until
        return (
            (base_learning_rate - warmup_initial_learning_rate) * fraction
            + warmup_initial_learning_rate
        )
    completed_steps = sum(iteration >= value for value in learning_rate_steps)
    return base_learning_rate * gamma**completed_steps
