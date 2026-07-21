#!/usr/bin/env python3
"""回归测试 ReID 官方 pyd 增强结构和每轮重复采样契约。"""

from __future__ import annotations

import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from train_reid import RepeatedDataset, build_reid_transforms  # noqa: E402


class _Indices(Dataset):
    """只返回基础索引，用于验证重复层不会改变样本身份。"""

    def __len__(self) -> int:
        return 3

    def __getitem__(self, index: int) -> int:
        return index


def _args(**overrides) -> Namespace:
    values = {
        "augmentation_profile": "official_pyd_structure",
        "no_horizontal_flip": False,
        "random_rotation_degrees": 15.0,
        "horizontal_flip_probability": 0.5,
        "vertical_flip_probability": 0.5,
        "random_crop_padding": 12,
    }
    values.update(overrides)
    return Namespace(**values)


def main() -> int:
    train, valid = build_reid_transforms(_args())
    names = [type(item).__name__ for item in train.transforms]
    assert names == [
        "Resize",
        "RandomRotation",
        "RandomHorizontalFlip",
        "RandomVerticalFlip",
        "RandomCrop",
        "ToTensor",
        "Normalize",
    ]
    assert [type(item).__name__ for item in valid.transforms] == [
        "ToTensor",
        "Normalize",
    ]

    # 非方形输入也必须在旋转、padding crop后稳定得到模型需要的3×224×224。
    image = Image.fromarray(np.full((180, 260, 3), 127, dtype=np.uint8))
    assert tuple(train(image).shape) == (3, 224, 224)
    square = Image.fromarray(np.full((224, 224, 3), 127, dtype=np.uint8))
    assert tuple(valid(square).shape) == (3, 224, 224)

    repeated = RepeatedDataset(_Indices(), 10)
    assert len(repeated) == 30
    assert [repeated[index] for index in range(7)] == [0, 1, 2, 0, 1, 2, 0]

    try:
        build_reid_transforms(_args(random_crop_padding=None))
    except ValueError as error:
        assert "random_crop_padding" in str(error)
    else:
        raise AssertionError("缺失官方增强数值时必须拒绝启动")

    try:
        build_reid_transforms(_args(horizontal_flip_probability=1.1))
    except ValueError as error:
        assert "horizontal-flip-probability" in str(error)
    else:
        raise AssertionError("非法翻转概率必须拒绝")

    print("REID_OFFICIAL_AUGMENTATION_OK repeat=10 effective=30")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
