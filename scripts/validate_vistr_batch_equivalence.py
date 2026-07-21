#!/usr/bin/env python3
"""验证Linux VisTR批处理补丁与发布版batch=1/逐样本计算数值等价。"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_vistr import register_release_namespaces
from sbea_linux.training import install_batched_vistr_forward


def _tensor_map(value: Any, prefix: str = "") -> dict[str, torch.Tensor]:
    """把输出中的tensor递归展平，保证aux decoder层也参与逐项比较。"""

    if torch.is_tensor(value):
        return {prefix: value}
    result: dict[str, torch.Tensor] = {}
    if isinstance(value, dict):
        for key, item in value.items():
            result.update(_tensor_map(item, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            result.update(_tensor_map(item, f"{prefix}[{index}]"))
    else:
        raise TypeError(f"VisTR输出出现不支持的类型: {prefix}={type(value)!r}")
    return result


def _maximum_difference(left: Any, right: Any) -> tuple[float, dict[str, float]]:
    left_map = _tensor_map(left)
    right_map = _tensor_map(right)
    if left_map.keys() != right_map.keys():
        raise RuntimeError("VisTR输出字段不一致")
    differences = {
        key: float((left_map[key].detach().cpu() - right_map[key].detach().cpu()).abs().max())
        for key in left_map
    }
    return max(differences.values(), default=0.0), differences


def _concatenate_outputs(outputs: list[dict[str, Any]]) -> dict[str, Any]:
    """把发布版逐样本输出恢复为批输出，用作batch=N金标准。"""

    result: dict[str, Any] = {}
    for key in ("pred_logits", "pred_boxes", "pred_masks"):
        result[key] = torch.cat([value[key] for value in outputs], dim=0)
    if "aux_outputs" in outputs[0]:
        result["aux_outputs"] = [
            {
                key: torch.cat([value["aux_outputs"][layer][key] for value in outputs], dim=0)
                for key in outputs[0]["aux_outputs"][layer]
            }
            for layer in range(len(outputs[0]["aux_outputs"]))
        ]
    return result


def _weighted_loss(criterion: torch.nn.Module, outputs: dict, targets: list[dict]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    values = criterion(outputs, targets)
    total = sum(
        value * criterion.weight_dict[key]
        for key, value in values.items()
        if key in criterion.weight_dict
    )
    return total, values


def _gradients(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.grad.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }


def _gradient_difference(
    left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]
) -> tuple[float, str, int]:
    if left.keys() != right.keys():
        missing_left = sorted(right.keys() - left.keys())
        missing_right = sorted(left.keys() - right.keys())
        raise RuntimeError(
            f"梯度字段不一致: only_left={missing_right}, only_right={missing_left}"
        )
    maximum = -1.0
    maximum_name = ""
    for name in left:
        difference = float((left[name] - right[name]).abs().max())
        if difference > maximum:
            maximum = difference
            maximum_name = name
    return max(maximum, 0.0), maximum_name, len(left)


def _targets_to_device(targets: list[dict], device: torch.device) -> list[dict]:
    return [{key: value.to(device) for key, value in target.items()} for target in targets]


def _plot(metrics: dict[str, float], output: Path) -> None:
    labels = list(metrics)
    values = [max(metrics[label], 1e-12) for label in labels]
    figure, axis = plt.subplots(figsize=(11, 5.5), constrained_layout=True)
    axis.bar(labels, values, color=["#4c78a8", "#72b7b2", "#f58518", "#e45756"])
    axis.set_yscale("log")
    axis.set_ylabel("Maximum absolute difference (log scale)")
    axis.set_title("VisTR Linux Batch Equivalence")
    axis.grid(axis="y", alpha=0.25)
    axis.tick_params(axis="x", rotation=12)
    for index, value in enumerate(values):
        axis.text(index, value * 1.25, f"{metrics[labels[index]]:.3e}", ha="center")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--output-tolerance", type=float, default=1e-4)
    parser.add_argument("--loss-tolerance", type=float, default=1e-4)
    parser.add_argument("--gradient-tolerance", type=float, default=2e-4)
    args = parser.parse_args()
    if args.batch_size < 2 or min(
        args.output_tolerance, args.loss_tolerance, args.gradient_tolerance
    ) <= 0:
        raise ValueError("batch-size至少为2且容差必须为正")
    if not torch.cuda.is_available() or not args.device.startswith("cuda:"):
        raise RuntimeError("VisTR等价测试要求CUDA")

    tracker = args.repo / "SBeA_tracker" / "SBeA-Windows-main"
    vistr_root = tracker / "SocialBehaviorAtlas" / "train_utils" / "vistr"
    register_release_namespaces(tracker, vistr_root)
    import SocialBehaviorAtlas.train_utils.vistr.util.misc as utils
    from SocialBehaviorAtlas.train_utils.vistr.datasets import build_dataset
    from SocialBehaviorAtlas.train_utils.vistr.models import build_model

    saved = torch.load(args.checkpoint, map_location="cpu")
    if "args" not in saved or "model" not in saved:
        raise RuntimeError("VisTR checkpoint缺少args/model")
    model_args = copy.deepcopy(saved["args"])
    model_args.device = args.device
    model_args.dataset_file = "ytvos"
    model_args.ytvos_path = str(args.dataset_root)
    model_args.masks = True
    dataset = build_dataset(image_set="train", args=model_args)
    if len(dataset) < args.batch_size:
        raise RuntimeError("公开训练集不足以执行batch等价测试")
    # 只读取一次带随机增强的样本，随后官方与补丁路径共享完全相同的输入。
    torch.manual_seed(20260718)
    np.random.seed(20260718)
    materialized = [dataset[index] for index in range(args.batch_size)]
    batch_samples, batch_targets_cpu = utils.collate_fn(materialized)
    frame_count = int(model_args.num_frames)
    if int(batch_samples.tensors.shape[0]) != args.batch_size * frame_count:
        raise RuntimeError("VisTR collate后的帧数与batch_size*num_frames不一致")
    # 金标准必须与批路径拥有完全相同的空间padding。若分别collate单样本，随机缩放
    # 后的H/W不同，mask输出无法逐值比较；这里从同一个批NestedTensor按clip切片。
    maximum_target_height = max(int(target["masks"].shape[-2]) for target in batch_targets_cpu)
    maximum_target_width = max(int(target["masks"].shape[-1]) for target in batch_targets_cpu)
    padded_targets_cpu = []
    for target in batch_targets_cpu:
        padded = dict(target)
        padded["masks"] = F.pad(
            target["masks"],
            (
                0,
                maximum_target_width - int(target["masks"].shape[-1]),
                0,
                maximum_target_height - int(target["masks"].shape[-2]),
            ),
        )
        padded_targets_cpu.append(padded)
    singleton_batches = [
        (
            utils.NestedTensor(
                batch_samples.tensors[index * frame_count : (index + 1) * frame_count],
                batch_samples.mask[index * frame_count : (index + 1) * frame_count],
            ),
            [padded_targets_cpu[index]],
        )
        for index in range(args.batch_size)
    ]

    official, criterion, _ = build_model(copy.deepcopy(model_args))
    patched, _, _ = build_model(copy.deepcopy(model_args))
    official.load_state_dict(saved["model"], strict=True)
    patched.load_state_dict(saved["model"], strict=True)
    patch_metadata = install_batched_vistr_forward(patched)
    device = torch.device(args.device)
    official.to(device).eval()
    patched.to(device).eval()
    criterion.to(device).eval()

    singleton_samples, singleton_targets_cpu = singleton_batches[0]
    singleton_samples = singleton_samples.to(device)
    singleton_targets = _targets_to_device(singleton_targets_cpu, device)
    batch_samples = batch_samples.to(device)
    batch_targets = _targets_to_device(batch_targets_cpu, device)
    singleton_device_batches = [
        (samples.to(device), _targets_to_device(targets, device))
        for samples, targets in singleton_batches
    ]

    with torch.no_grad():
        official_single_output = official(singleton_samples)
        patched_single_output = patched(singleton_samples)
        batch_output = patched(batch_samples)
        sequential_outputs = [official(samples) for samples, _ in singleton_device_batches]
        sequential_output = _concatenate_outputs(sequential_outputs)
    single_output_difference, single_output_fields = _maximum_difference(
        official_single_output, patched_single_output
    )
    batch_output_difference, batch_output_fields = _maximum_difference(
        sequential_output, batch_output
    )

    with torch.no_grad():
        _, batch_loss_values = _weighted_loss(criterion, batch_output, batch_targets)
        sequential_loss_values = []
        for output, (_, targets) in zip(sequential_outputs, singleton_device_batches):
            _, values = _weighted_loss(criterion, output, targets)
            sequential_loss_values.append(values)
    common_losses = sorted(set(batch_loss_values).intersection(*map(set, sequential_loss_values)))
    loss_differences = {
        key: float(
            (
                batch_loss_values[key]
                - torch.stack([value[key] for value in sequential_loss_values]).mean()
            )
            .abs()
            .cpu()
        )
        for key in common_losses
    }
    batch_loss_difference = max(loss_differences.values(), default=0.0)

    # batch=1梯度：发布版与补丁版使用相同权重、输入和criterion。
    official.zero_grad(set_to_none=True)
    total, _ = _weighted_loss(criterion, official(singleton_samples), singleton_targets)
    total.backward()
    official_single_gradients = _gradients(official)
    patched.zero_grad(set_to_none=True)
    total, _ = _weighted_loss(criterion, patched(singleton_samples), singleton_targets)
    total.backward()
    patched_single_gradients = _gradients(patched)
    single_gradient_difference, single_gradient_parameter, single_gradient_count = (
        _gradient_difference(official_single_gradients, patched_single_gradients)
    )
    del official_single_gradients, patched_single_gradients

    # batch=N梯度金标准：发布版逐样本loss取均值后累积反向。
    patched.zero_grad(set_to_none=True)
    total, _ = _weighted_loss(criterion, patched(batch_samples), batch_targets)
    total.backward()
    batch_gradients = _gradients(patched)
    official.zero_grad(set_to_none=True)
    for samples, targets in singleton_device_batches:
        total, _ = _weighted_loss(criterion, official(samples), targets)
        (total / args.batch_size).backward()
    sequential_gradients = _gradients(official)
    batch_gradient_difference, batch_gradient_parameter, batch_gradient_count = (
        _gradient_difference(sequential_gradients, batch_gradients)
    )

    measured = {
        "batch1_output": single_output_difference,
        "batchN_output": batch_output_difference,
        "batchN_loss": batch_loss_difference,
        "batchN_gradient": batch_gradient_difference,
    }
    passed = (
        max(single_output_difference, batch_output_difference) <= args.output_tolerance
        and batch_loss_difference <= args.loss_tolerance
        and max(single_gradient_difference, batch_gradient_difference)
        <= args.gradient_tolerance
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot = args.output_dir / "vistr_batch_equivalence.png"
    _plot(measured, plot)
    result = {
        "success": passed,
        "checkpoint": str(args.checkpoint),
        "dataset_root": str(args.dataset_root),
        "batch_size": args.batch_size,
        "patch": patch_metadata,
        "tolerances": {
            "output": args.output_tolerance,
            "loss": args.loss_tolerance,
            "gradient": args.gradient_tolerance,
        },
        "maximum_absolute_differences": {
            **measured,
            "batch1_gradient": single_gradient_difference,
        },
        "maximum_difference_parameters": {
            "batch1_gradient": single_gradient_parameter,
            "batchN_gradient": batch_gradient_parameter,
        },
        "compared_gradient_parameter_counts": {
            "batch1": single_gradient_count,
            "batchN": batch_gradient_count,
        },
        "batch1_output_field_differences": single_output_fields,
        "batchN_output_field_differences": batch_output_fields,
        "batchN_loss_differences": loss_differences,
        "gpu": torch.cuda.get_device_name(device),
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device),
        "output_files": [plot.name],
    }
    report = args.output_dir / "vistr_batch_equivalence.json"
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    if not all(math.isfinite(value) for value in measured.values()):
        raise RuntimeError("VisTR等价指标出现非有限数")
    if not passed:
        raise RuntimeError(f"VisTR批处理不满足数值容差: {measured}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
