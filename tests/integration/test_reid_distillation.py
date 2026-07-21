#!/usr/bin/env python3
"""ReID蒸馏损失的数值、梯度和错误契约回归。"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from training.reid.train import run_epoch, teacher_logits_cache
from training.common.reid_distillation import (
    reid_distillation_loss,
    reid_feature_alignment_loss,
)


class TinyEfficientNet(nn.Module):
    """仅用于验证EfficientNet特征缓存/训练接口的轻量网络。"""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Conv2d(3, 1792, kernel_size=1)
        self._avg_pooling = nn.AdaptiveAvgPool2d(1)
        self._dropout = nn.Identity()
        self._fc = nn.Linear(1792, 2)

    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        return self.features(images)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        pooled = self._avg_pooling(self.extract_features(images)).flatten(1)
        return self._fc(self._dropout(pooled))


def main() -> int:
    student = torch.tensor(
        [[2.0, 0.5, -1.0], [0.2, 1.3, -0.4]], requires_grad=True
    )
    teacher = torch.tensor([[3.0, 0.2, -1.0], [0.1, 2.5, -0.8]])
    targets = torch.tensor([0, 1])
    plain = reid_distillation_loss(student, targets, label_smoothing=0.1)
    distilled = reid_distillation_loss(
        student,
        targets,
        label_smoothing=0.1,
        teacher_logits=teacher,
        alpha=0.7,
        temperature=2.0,
    )
    if not torch.isfinite(plain) or not torch.isfinite(distilled):
        raise AssertionError("ReID distillation produced non-finite loss")
    distilled.backward()
    if student.grad is None or not torch.isfinite(student.grad).all():
        raise AssertionError("ReID distillation produced invalid student gradients")
    student_features = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], requires_grad=True
    )
    teacher_features = torch.tensor([[0.8, 0.2, 0.0], [0.1, 0.9, 0.0]])
    feature_loss = reid_feature_alignment_loss(
        student_features, teacher_features
    )
    if not torch.isfinite(feature_loss) or not 0 <= feature_loss <= 2:
        raise AssertionError("ReID feature distillation loss is invalid")
    feature_loss.backward()
    if student_features.grad is None or not torch.isfinite(student_features.grad).all():
        raise AssertionError("ReID feature distillation gradient is invalid")
    try:
        reid_feature_alignment_loss(student_features, teacher_features[:, :2])
    except ValueError:
        pass
    else:
        raise AssertionError("Mismatched ReID feature shapes must be rejected")
    cases = [
        {"teacher_logits": teacher, "alpha": 0.0},
        {"teacher_logits": None, "alpha": 0.5},
        {"teacher_logits": teacher[:, :2], "alpha": 0.5},
    ]
    rejected = 0
    for case in cases:
        try:
            reid_distillation_loss(
                student.detach(), targets, label_smoothing=0.1,
                temperature=2.0, **case,
            )
        except ValueError:
            rejected += 1
    if rejected != len(cases):
        raise AssertionError("Invalid ReID distillation contracts were accepted")

    images = torch.randn(4, 3, 2, 2)
    batch_targets = torch.tensor([0, 1, 0, 1])
    indices = torch.arange(4)
    loader = DataLoader(
        TensorDataset(images, batch_targets, indices), batch_size=2, shuffle=True
    )
    model = nn.Sequential(nn.Flatten(), nn.Linear(12, 2))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()
    cached_logits = torch.randn(4, 2)
    cached_loss, cached_accuracy = run_epoch(
        model,
        loader,
        criterion,
        torch.device("cpu"),
        optimizer,
        scaler=None,
        use_amp=False,
        channels_last=False,
        cached_teacher_logits=cached_logits,
        label_smoothing=0.0,
        distillation_alpha=0.5,
        distillation_temperature=2.0,
    )
    if not torch.isfinite(torch.tensor(cached_loss)) or not 0 <= cached_accuracy <= 1:
        raise AssertionError("Cached teacher run_epoch produced invalid metrics")
    plain_epoch_loss, plain_epoch_accuracy = run_epoch(
        model,
        loader,
        criterion,
        torch.device("cpu"),
        optimizer,
        scaler=None,
        use_amp=False,
        channels_last=False,
        cached_teacher_logits=None,
        label_smoothing=0.0,
        distillation_alpha=0.0,
        distillation_temperature=1.0,
    )
    if not torch.isfinite(torch.tensor(plain_epoch_loss)) or not 0 <= plain_epoch_accuracy <= 1:
        raise AssertionError("Plain run_epoch produced invalid metrics")
    with tempfile.TemporaryDirectory() as directory:
        feature_model = TinyEfficientNet()
        cache_path = Path(directory) / "teacher_cache.pt"
        feature_logits, feature_cache = teacher_logits_cache(
            model=feature_model,
            loader=loader,
            device=torch.device("cpu"),
            use_amp=False,
            channels_last=False,
            cache_path=cache_path,
            contract={"test": "feature-cache-v1"},
            class_count=2,
            cache_features=True,
        )
        assert feature_logits.shape == (4, 2)
        assert feature_cache is not None and feature_cache.shape == (4, 1792)
        student_model = TinyEfficientNet()
        feature_optimizer = torch.optim.SGD(student_model.parameters(), lr=0.01)
        feature_epoch_loss, feature_epoch_accuracy = run_epoch(
            student_model,
            loader,
            criterion,
            torch.device("cpu"),
            feature_optimizer,
            scaler=None,
            use_amp=False,
            channels_last=False,
            cached_teacher_logits=feature_logits,
            label_smoothing=0.0,
            distillation_alpha=0.9,
            distillation_temperature=1.0,
            cached_teacher_features=feature_cache,
            feature_distillation_weight=1.0,
        )
        if not torch.isfinite(torch.tensor(feature_epoch_loss)):
            raise AssertionError("Feature-distilled run_epoch produced invalid loss")
        if not 0 <= feature_epoch_accuracy <= 1:
            raise AssertionError("Feature-distilled run_epoch produced invalid accuracy")
    print(
        json.dumps(
            {
                "success": True,
                "plain_loss": float(plain),
                "distilled_loss": float(distilled),
                "feature_distillation_loss": float(feature_loss),
                "invalid_cases_rejected": rejected,
                "cached_epoch_loss": cached_loss,
                "cached_epoch_accuracy": cached_accuracy,
                "plain_epoch_loss": plain_epoch_loss,
                "plain_epoch_accuracy": plain_epoch_accuracy,
                "feature_epoch_loss": feature_epoch_loss,
                "feature_epoch_accuracy": feature_epoch_accuracy,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
