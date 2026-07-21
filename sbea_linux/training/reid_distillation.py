"""EfficientNet身份分类的可审计教师蒸馏损失。"""

from __future__ import annotations

import torch
from torch.nn import functional as F


def reid_distillation_loss(
    student_logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    label_smoothing: float,
    teacher_logits: torch.Tensor | None = None,
    alpha: float = 0.0,
    temperature: float = 1.0,
) -> torch.Tensor:
    """组合人工身份交叉熵和教师软目标KL；教师张量不会反向传播。"""

    if student_logits.ndim != 2 or targets.ndim != 1:
        raise ValueError("ReID logits/targets shape is invalid")
    if student_logits.shape[0] != targets.shape[0]:
        raise ValueError("ReID logits and targets batch sizes differ")
    if not 0 <= label_smoothing < 1:
        raise ValueError("label_smoothing must be in [0,1)")
    if not 0 <= alpha < 1 or temperature <= 0:
        raise ValueError("distillation alpha must be in [0,1) and temperature positive")
    supervised = F.cross_entropy(
        student_logits, targets, label_smoothing=label_smoothing
    )
    if teacher_logits is None:
        if alpha != 0:
            raise ValueError("positive distillation alpha requires teacher logits")
        return supervised
    if teacher_logits.shape != student_logits.shape:
        raise ValueError("teacher and student logits shapes differ")
    if alpha <= 0:
        raise ValueError("teacher logits require positive distillation alpha")
    scaled_student = F.log_softmax(student_logits / temperature, dim=1)
    scaled_teacher = F.softmax(teacher_logits.detach() / temperature, dim=1)
    distillation = F.kl_div(
        scaled_student, scaled_teacher, reduction="batchmean"
    ) * (temperature * temperature)
    return (1.0 - alpha) * supervised + alpha * distillation


def reid_feature_alignment_loss(
    student_features: torch.Tensor,
    teacher_features: torch.Tensor,
) -> torch.Tensor:
    """用单位化余弦距离传递教师的身份表征，而不是只拟合10类logits。

    EfficientNet-B4全局池化后为1,792维。先逐样本L2单位化可避免教师特征
    绝对幅值主导梯度，也使该损失在不同batch和AMP尺度下保持可比较。
    """

    if student_features.ndim != 2 or teacher_features.ndim != 2:
        raise ValueError("ReID teacher/student features must be two-dimensional")
    if student_features.shape != teacher_features.shape:
        raise ValueError("ReID teacher/student feature shapes differ")
    if student_features.shape[0] == 0 or student_features.shape[1] == 0:
        raise ValueError("ReID teacher/student features cannot be empty")
    teacher = teacher_features.detach().to(dtype=student_features.dtype)
    student_normalized = F.normalize(student_features, p=2, dim=1)
    teacher_normalized = F.normalize(teacher, p=2, dim=1)
    return (1.0 - (student_normalized * teacher_normalized).sum(dim=1)).mean()
