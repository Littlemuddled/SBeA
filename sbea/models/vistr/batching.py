"""为 VisTR 模型实例增加语义等价的多 clip 批处理入口。

VisTR 的掩码头按单个 clip 组织中间张量。为避免改变模型数值语义，本模块在同一
GPU 上逐 clip 调用模型原始前向，再沿批维拼接输出。该兼容层只安装到当前模型
实例，不修改模型类或检查点结构；``batch_size=1`` 时完全走原始前向。
"""

from __future__ import annotations

import importlib
import types
from typing import Any, Dict

import torch


def _concatenate_single_sample_outputs(outputs: list[Dict[str, Any]]) -> Dict[str, Any]:
    """沿批维拼接逐 clip 输出，并保留 Transformer 解码器辅助层。"""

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
    """逐 clip 执行原始计算图，再恢复标准批输出。

    将多个 clip 的实例张量直接合并后送入 DCN/Conv3d 会改变掩码 logit、损失和
    梯度，因此这里不做不等价的向量化。模型和输入仍驻留在同一 GPU，避免主机与
    设备之间重复拷贝。
    """

    model_module = importlib.import_module(self.__class__.__module__)
    nested_tensor_type = model_module.NestedTensor
    if not isinstance(samples, nested_tensor_type):
        samples = model_module.nested_tensor_from_tensor_list(samples)

    frame_count = int(self.vistr.num_frames)
    packed_frame_count = int(samples.tensors.shape[0])
    if packed_frame_count % frame_count:
        raise RuntimeError(
            "VisTR 输入帧数不能被 clip 帧数整除: "
            f"packed_frames={packed_frame_count}, num_frames={frame_count}"
        )

    batch_size = packed_frame_count // frame_count
    original_forward = self.__dict__.get("_sbea_single_sample_forward")
    if original_forward is None:
        raise RuntimeError("VisTR 原始 forward 引用缺失")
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
    return _concatenate_single_sample_outputs(outputs)


def install_batched_vistr_forward(model: torch.nn.Module) -> Dict[str, Any]:
    """在单个 VisTR 模型实例上安装批处理兼容前向方法。"""

    if not hasattr(model, "vistr") or not hasattr(model, "insmask_head"):
        raise TypeError("目标模型不是预期的 VisTRsegm，拒绝静默替换 forward")

    original_forward = model.forward
    # 使用 object.__setattr__，避免 PyTorch 把绑定方法登记成 Module 子对象。
    object.__setattr__(model, "_sbea_single_sample_forward", original_forward)
    model.forward = types.MethodType(_equivalent_batched_forward, model)
    return {
        "installed": True,
        "scope": "model_instance_only",
        "original_forward_module": getattr(original_forward, "__module__", None),
        "implementation": f"{__name__}._equivalent_batched_forward",
        "supports_batch_size": ">=1",
        "execution": "single-GPU sequential clips with batched output assembly",
        "source_model_modified": False,
    }
