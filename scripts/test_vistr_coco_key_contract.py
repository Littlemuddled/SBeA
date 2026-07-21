#!/usr/bin/env python3
"""不依赖PyTorch的VisTR COCO/SBeA键契约测试。"""

from __future__ import annotations

from sbea_linux.training.vistr_initialization import (
    EXPECTED_RANDOM_TARGET_KEYS,
    EXPECTED_UNEXPECTED_SOURCE_KEYS,
    RESET_HEAD_KEYS,
    validate_coco_key_contract,
)


def main() -> int:
    shared = {"backbone.conv", "transformer.encoder"}
    source = shared | RESET_HEAD_KEYS | EXPECTED_UNEXPECTED_SOURCE_KEYS
    target = shared | EXPECTED_RANDOM_TARGET_KEYS
    result = validate_coco_key_contract(source, target)
    assert result["loaded_tensor_count"] == 2
    assert result["reset_head_count"] == 3
    try:
        validate_coco_key_contract(source | {"unknown.weight"}, target)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Unknown source key was silently accepted")
    print("vistr_coco_key_contract_test=passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

