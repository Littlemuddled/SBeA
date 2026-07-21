"""VisTR 每帧实例数、query 数量和任务权重适配契约。"""

from __future__ import annotations

from typing import Any


QUERY_EMBEDDING_KEY = "vistr.query_embed.weight"


def checkpoint_instance_count(model_args: Any) -> int:
    """从checkpoint架构参数读取每帧实例查询数并核对matcher配置。"""

    frame_count = int(getattr(model_args, "num_frames"))
    query_count = int(getattr(model_args, "num_queries"))
    if frame_count < 1 or query_count < 1 or query_count % frame_count:
        raise RuntimeError(
            f"VisTR num_queries={query_count} must be positive and divisible by "
            f"num_frames={frame_count}"
        )
    instance_count = query_count // frame_count
    matcher_count = int(getattr(model_args, "num_out", instance_count))
    if matcher_count != instance_count:
        raise RuntimeError(
            f"VisTR matcher num_out={matcher_count} differs from instances/frame={instance_count}"
        )
    return instance_count


def configure_instances_per_frame(
    model_args: Any,
    requested: int | None,
    *,
    allow_resize: bool,
) -> dict[str, int | bool]:
    """配置模型query和matcher数量；resume时禁止改变架构。"""

    source = checkpoint_instance_count(model_args)
    target = source if requested is None else int(requested)
    if target < 1:
        raise ValueError("VisTR instances-per-frame must be positive")
    resized = target != source
    if resized and not allow_resize:
        raise RuntimeError(
            f"Cannot change VisTR instances/frame while resuming: {source} -> {target}"
        )
    frame_count = int(model_args.num_frames)
    model_args.num_queries = frame_count * target
    model_args.num_out = target
    return {
        "source_instances_per_frame": source,
        "target_instances_per_frame": target,
        "num_frames": frame_count,
        "num_queries": int(model_args.num_queries),
        "query_embedding_resized": resized,
    }


def load_task_weights_with_query_resize(
    model: Any, state_dict: dict[str, Any]
) -> dict[str, Any]:
    """严格加载任务权重；只有 query 数量变化时允许重置 query embedding。"""

    if QUERY_EMBEDDING_KEY not in state_dict:
        raise RuntimeError(f"VisTR task checkpoint lacks {QUERY_EMBEDDING_KEY}")
    target_state = model.state_dict()
    if QUERY_EMBEDDING_KEY not in target_state:
        raise RuntimeError(f"VisTR target model lacks {QUERY_EMBEDDING_KEY}")
    source_shape = tuple(state_dict[QUERY_EMBEDDING_KEY].shape)
    target_shape = tuple(target_state[QUERY_EMBEDDING_KEY].shape)
    if source_shape == target_shape:
        result = model.load_state_dict(state_dict, strict=True)
        return {
            "query_embedding_resized": False,
            "source_query_shape": source_shape,
            "target_query_shape": target_shape,
            "missing_keys": list(result.missing_keys),
            "unexpected_keys": list(result.unexpected_keys),
        }
    transferable = dict(state_dict)
    transferable.pop(QUERY_EMBEDDING_KEY)
    result = model.load_state_dict(transferable, strict=False)
    if set(result.missing_keys) != {QUERY_EMBEDDING_KEY} or result.unexpected_keys:
        raise RuntimeError(
            "VisTR instance-count transfer changed keys other than query embedding: "
            f"missing={result.missing_keys}, unexpected={result.unexpected_keys}"
        )
    return {
        "query_embedding_resized": True,
        "source_query_shape": source_shape,
        "target_query_shape": target_shape,
        "missing_keys": list(result.missing_keys),
        "unexpected_keys": list(result.unexpected_keys),
    }


def validate_expected_instance_count(actual: int, expected: int | None) -> None:
    """在视频解码前核对checkpoint输出实例数与数据配置。"""

    if actual < 1:
        raise RuntimeError(f"VisTR checkpoint has invalid instance count: {actual}")
    if expected is not None and int(expected) != actual:
        raise RuntimeError(
            f"VisTR checkpoint instances/frame={actual} differs from configured animal_count={expected}"
        )
