"""使发布版 VisTR 掩码头支持真正的多样本批处理。

发布版 ``VisTRsegm.forward`` 在最后一步把输出固定 reshape 成 batch=1，因而
官方代码只能在 ``batch_size=1`` 时工作。本模块不修改官方源码，而是在 Linux
训练入口创建模型后，仅替换该模型实例的 ``forward`` 方法。

除批维整理外，骨干网络、Transformer、二维掩码头和三维实例掩码头均继续使用
发布版对象及其参数；batch=1 时张量排列与发布实现保持一致。
"""

from __future__ import annotations

import importlib
import types
from typing import Any, Dict

import torch


def _batched_forward(self: torch.nn.Module, samples: Any) -> Dict[str, Any]:
    """执行支持 ``batch_size >= 1`` 的 VisTR 分割前向传播。

    ``self`` 是发布版 ``VisTRsegm`` 实例。运行时从它所属的官方模块取得
    ``NestedTensor`` 等工具，避免复制或修改官方 Python 包。
    """

    release_module = importlib.import_module(self.__class__.__module__)
    nested_tensor_type = release_module.NestedTensor
    if not isinstance(samples, nested_tensor_type):
        samples = release_module.nested_tensor_from_tensor_list(samples)

    features, pos = self.vistr.backbone(samples)
    packed_frame_count = int(features[-1].tensors.shape[0])
    frame_count = int(self.vistr.num_frames)
    if packed_frame_count % frame_count != 0:
        raise RuntimeError(
            "VisTR 输入帧数不能被 clip 帧数整除: "
            f"packed_frames={packed_frame_count}, num_frames={frame_count}"
        )
    batch_size = packed_frame_count // frame_count

    src, padding_mask = features[-1].decompose()
    if padding_mask is None:
        raise RuntimeError("VisTR backbone 没有返回 padding mask")
    src_proj = self.vistr.input_proj(src)
    _, channel_count, small_height, small_width = src_proj.shape
    src_proj = (
        src_proj.reshape(
            batch_size,
            frame_count,
            channel_count,
            small_height,
            small_width,
        )
        .permute(0, 2, 1, 3, 4)
        .flatten(-2)
    )
    padding_mask = padding_mask.reshape(
        batch_size, frame_count, small_height * small_width
    )
    pos = pos[-1].permute(0, 2, 1, 3, 4).flatten(-2)

    hidden_states, memory = self.vistr.transformer(
        src_proj,
        padding_mask,
        self.vistr.query_embed.weight,
        pos,
    )
    outputs_class = self.vistr.class_embed(hidden_states)
    outputs_coord = self.vistr.bbox_embed(hidden_states).sigmoid()
    output: Dict[str, Any] = {
        "pred_logits": outputs_class[-1],
        "pred_boxes": outputs_coord[-1],
    }
    if self.vistr.aux_loss:
        output["aux_outputs"] = self.vistr._set_aux_loss(
            outputs_class, outputs_coord
        )

    # 发布版 FPN 的前三层仍按“batch 中所有 clip 的帧”打包，先恢复 B×F。
    for feature_index in range(3):
        _, feature_channels, height, width = features[feature_index].tensors.shape
        features[feature_index].tensors = features[feature_index].tensors.reshape(
            batch_size,
            frame_count,
            feature_channels,
            height,
            width,
        )

    queries_per_frame = int(self.vistr.num_queries) // frame_count
    if queries_per_frame * frame_count != int(self.vistr.num_queries):
        raise RuntimeError(
            "VisTR query 数不能被 clip 帧数整除: "
            f"queries={self.vistr.num_queries}, num_frames={frame_count}"
        )

    masks_by_frame = []
    for frame_index in range(frame_count):
        query_start = frame_index * queries_per_frame
        query_end = (frame_index + 1) * queries_per_frame
        hidden_frame = hidden_states[-1][:, query_start:query_end, :]
        memory_frame = memory[:, :, frame_index, :].reshape(
            batch_size, channel_count, small_height, small_width
        )
        padding_frame = padding_mask[:, frame_index, :].reshape(
            batch_size, small_height, small_width
        )
        bbox_mask = self.bbox_attention(
            hidden_frame, memory_frame, mask=padding_frame
        )
        frame_mask = self.mask_head(
            memory_frame,
            bbox_mask,
            [
                features[2].tensors[:, frame_index],
                features[1].tensors[:, frame_index],
                features[0].tensors[:, frame_index],
            ],
        )
        frame_mask = frame_mask.view(
            batch_size,
            queries_per_frame,
            24,
            frame_mask.shape[-2],
            frame_mask.shape[-1],
        )
        masks_by_frame.append(frame_mask)

    # B,F,N,24,H,W -> B,N,24,F,H,W。把 B×N 合并送入同一个 Conv3d，
    # 与发布版逐实例调用完全同义，但能让 4090D 更充分并行。
    frame_masks = torch.stack(masks_by_frame, dim=1)
    height, width = frame_masks.shape[-2:]
    instance_inputs = (
        frame_masks.permute(0, 2, 3, 1, 4, 5)
        .contiguous()
        .reshape(batch_size * queries_per_frame, 24, frame_count, height, width)
    )
    instance_masks = self.insmask_head(instance_inputs)
    instance_masks = instance_masks.reshape(
        batch_size, queries_per_frame, frame_count, height, width
    )
    # query 顺序必须是 frame-major，才能与 pred_logits/pred_boxes 对齐。
    output["pred_masks"] = (
        instance_masks.permute(0, 2, 1, 3, 4)
        .contiguous()
        .reshape(batch_size, int(self.vistr.num_queries), height, width)
    )
    return output


def _concatenate_official_outputs(outputs: list[Dict[str, Any]]) -> Dict[str, Any]:
    """沿批维拼接逐clip发布版输出，保留decoder辅助层。"""

    result: Dict[str, Any] = {
        key: torch.cat([output[key] for output in outputs], dim=0)
        for key in ("pred_logits", "pred_boxes", "pred_masks")
    }
    if "aux_outputs" in outputs[0]:
        result["aux_outputs"] = [
            {
                key: torch.cat(
                    [output["aux_outputs"][layer][key] for output in outputs], dim=0
                )
                for key in outputs[0]["aux_outputs"][layer]
            }
            for layer in range(len(outputs[0]["aux_outputs"]))
        ]
    return result


def _equivalent_batched_forward(
    self: torch.nn.Module, samples: Any
) -> Dict[str, Any]:
    """在GPU逐clip调用发布版forward，再恢复真正的批输出。

    早期迁移曾把B×实例一起送入DCN/Conv3d以追求速度。真实两样本验证发现mask
    logit、loss和梯度均不等价，因此该向量化实现只保留用于追溯，不再作为训练默认。
    这里对每个clip使用发布版原始计算图；batch=1直接原样调用，batch>1只负责切分和
    拼接，从而不替换YTVIS模型内部算法。
    """

    release_module = importlib.import_module(self.__class__.__module__)
    nested_tensor_type = release_module.NestedTensor
    if not isinstance(samples, nested_tensor_type):
        samples = release_module.nested_tensor_from_tensor_list(samples)
    frame_count = int(self.vistr.num_frames)
    packed_frame_count = int(samples.tensors.shape[0])
    if packed_frame_count % frame_count:
        raise RuntimeError(
            "VisTR 输入帧数不能被 clip 帧数整除: "
            f"packed_frames={packed_frame_count}, num_frames={frame_count}"
        )
    batch_size = packed_frame_count // frame_count
    original_forward = self.__dict__.get("_sbea_official_forward")
    if original_forward is None:
        raise RuntimeError("VisTR发布版forward引用缺失")
    if batch_size == 1:
        return original_forward(samples)
    outputs: list[Dict[str, Any]] = []
    for index in range(batch_size):
        start = index * frame_count
        stop = (index + 1) * frame_count
        clip = nested_tensor_type(
            samples.tensors[start:stop],
            samples.mask[start:stop] if samples.mask is not None else None,
        )
        outputs.append(original_forward(clip))
    return _concatenate_official_outputs(outputs)


def install_batched_vistr_forward(model: torch.nn.Module) -> Dict[str, Any]:
    """在单个发布版 VisTR 模型实例上安装批处理兼容前向方法。"""

    if not hasattr(model, "vistr") or not hasattr(model, "insmask_head"):
        raise TypeError(
            "目标模型不是预期的发布版 VisTRsegm，拒绝静默替换 forward"
        )
    original_forward = model.forward
    # 使用object.__setattr__，避免PyTorch把运行时绑定方法纳入Module子对象注册。
    object.__setattr__(model, "_sbea_official_forward", original_forward)
    model.forward = types.MethodType(_equivalent_batched_forward, model)
    return {
        "installed": True,
        "scope": "model_instance_only",
        "original_forward_module": getattr(original_forward, "__module__", None),
        "implementation": f"{__name__}._equivalent_batched_forward",
        "supports_batch_size": ">=1",
        "execution": "official forward sequentially per clip on the selected GPU",
        "vectorized_implementation_status": "retained but rejected by numerical equivalence test",
        "official_source_modified": False,
    }
