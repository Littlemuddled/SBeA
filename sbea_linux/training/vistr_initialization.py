"""VisTR官方COCO预训练权重到SBeA任务模型的兼容加载契约。"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Iterable, Mapping


RESET_HEAD_KEYS = {
    "vistr.class_embed.weight",
    "vistr.class_embed.bias",
    "vistr.query_embed.weight",
}

# ``384_coco_r101.pth``来自早期VisTR掩码头；SBeA发布模型改成DCN和insmask_head。
# 官方main.py使用strict=False，因此这些源键被忽略，下面的目标键保留任务随机初始化。
EXPECTED_UNEXPECTED_SOURCE_KEYS = {
    "mask_head.lay5.bias",
    "mask_head.lay5.weight",
    "mask_head.out_lay.bias",
    "mask_head.out_lay.weight",
}
EXPECTED_RANDOM_TARGET_KEYS = {
    "insmask_head.0.bias",
    "insmask_head.0.weight",
    "insmask_head.1.bias",
    "insmask_head.1.weight",
    "insmask_head.3.bias",
    "insmask_head.3.weight",
    "insmask_head.4.bias",
    "insmask_head.4.weight",
    "insmask_head.6.bias",
    "insmask_head.6.weight",
    "insmask_head.7.bias",
    "insmask_head.7.weight",
    "insmask_head.9.bias",
    "insmask_head.9.weight",
    "mask_head.conv_offset.bias",
    "mask_head.conv_offset.weight",
    "mask_head.dcn.weight",
    *RESET_HEAD_KEYS,
}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def validate_coco_key_contract(
    source_keys: Iterable[str], target_keys: Iterable[str]
) -> dict[str, Any]:
    """在加载大张量前验证发布版键集合，避免``strict=False``吞掉意外变化。"""

    source = set(source_keys)
    target = set(target_keys)
    missing_reset = RESET_HEAD_KEYS - source
    if missing_reset:
        raise RuntimeError(f"COCO checkpoint lacks reset heads: {sorted(missing_reset)}")
    filtered = source - RESET_HEAD_KEYS
    unexpected = filtered - target
    missing = target - filtered
    if unexpected != EXPECTED_UNEXPECTED_SOURCE_KEYS:
        raise RuntimeError(
            "Unexpected COCO-only VisTR keys differ from release contract: "
            f"actual={sorted(unexpected)} expected={sorted(EXPECTED_UNEXPECTED_SOURCE_KEYS)}"
        )
    if missing != EXPECTED_RANDOM_TARGET_KEYS:
        raise RuntimeError(
            "Random SBeA target keys differ from release contract: "
            f"actual={sorted(missing)} expected={sorted(EXPECTED_RANDOM_TARGET_KEYS)}"
        )
    return {
        "source_tensor_count": len(source),
        "reset_head_count": len(RESET_HEAD_KEYS),
        "loaded_tensor_count": len(filtered & target),
        "ignored_source_keys": sorted(unexpected),
        "random_target_keys": sorted(missing),
    }


def apply_coco_pretrained_weights(model: Any, checkpoint_path: Path) -> dict[str, Any]:
    """精确复现发布``main.py``的COCO加载规则并逐张量验收。"""

    import torch

    checkpoint_path = checkpoint_path.resolve()
    payload = torch.load(checkpoint_path, map_location="cpu")
    if set(payload) != {"model"} or not isinstance(payload["model"], Mapping):
        raise RuntimeError(
            f"Expected official COCO checkpoint with only a model mapping: {checkpoint_path}"
        )
    source = dict(payload["model"])
    target = model.state_dict()
    contract = validate_coco_key_contract(source, target)
    reset_shapes = {key: list(source[key].shape) for key in sorted(RESET_HEAD_KEYS)}
    for key in RESET_HEAD_KEYS:
        del source[key]
    shape_mismatch = {
        key: [list(value.shape), list(target[key].shape)]
        for key, value in source.items()
        if key in target and value.shape != target[key].shape
    }
    if shape_mismatch:
        raise RuntimeError(f"COCO/SBeA VisTR tensor shapes differ: {shape_mismatch}")
    result = model.load_state_dict(source, strict=False)
    if set(result.unexpected_keys) != EXPECTED_UNEXPECTED_SOURCE_KEYS:
        raise RuntimeError(f"PyTorch reported unexpected VisTR keys: {result.unexpected_keys}")
    if set(result.missing_keys) != EXPECTED_RANDOM_TARGET_KEYS:
        raise RuntimeError(f"PyTorch reported missing VisTR keys: {result.missing_keys}")
    after = model.state_dict()
    failed_exact = [
        key for key in source if key in after and not torch.equal(after[key].cpu(), source[key].cpu())
    ]
    if failed_exact:
        raise RuntimeError(f"COCO tensors were not loaded exactly: {failed_exact[:10]}")
    nonfinite = [key for key, value in source.items() if not torch.isfinite(value).all()]
    if nonfinite:
        raise RuntimeError(f"COCO checkpoint contains non-finite tensors: {nonfinite}")
    return {
        **contract,
        "mode": "official_vistr_coco_pretrained_with_sbea_heads_reset",
        "checkpoint": str(checkpoint_path),
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "reset_head_shapes": reset_shapes,
        "exact_loaded_tensor_count": contract["loaded_tensor_count"],
        "nonfinite_tensor_count": 0,
    }

