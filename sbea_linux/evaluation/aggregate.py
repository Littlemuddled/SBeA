"""独立模型评价的结构验收、指标汇总和人可读总览。

该模块故意不读取3D、身份或行为阶段状态。这样即使端到端流水线在任意下游阶段
失败，YOLACT、VisTR、ReID和DLC的评价仍能独立完成并留下可审计结果。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable

import cv2
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


EVALUATION_NAMES = (
    "yolact_valid",
    "yolact_test",
    "vistr_valid",
    "vistr_test",
    "reid_cross_session",
    "dlc_public_pose",
)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"评价摘要缺失或为空: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("success") is not True:
        raise RuntimeError(f"评价摘要没有明确成功: {path}")
    return value


def _contained_file(directory: Path, value: str) -> Path:
    """解析评价声明文件，并拒绝用目录外文件冒充当前评价产物。"""

    path = Path(value)
    if not path.is_absolute():
        path = directory / path
    resolved = path.resolve()
    if not resolved.is_relative_to(directory.resolve()):
        raise RuntimeError(f"评价产物逃逸输出目录: {resolved}")
    if not resolved.is_file() or resolved.stat().st_size == 0:
        raise RuntimeError(f"评价声明产物缺失或为空: {resolved}")
    return resolved


def _decode_visual(path: Path) -> int:
    """实际解码图片或视频采样帧，不能只检查扩展名和文件大小。"""

    suffix = path.suffix.lower()
    if suffix in {".png", ".jpg", ".jpeg"}:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None or min(image.shape[:2]) < 2 or float(image.std()) < 1e-3:
            raise RuntimeError(f"评价图片不可解码或近似常量: {path}")
        return 1
    if suffix not in {".mp4", ".avi", ".mov", ".mkv"}:
        return 0
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"评价视频不可打开: {path}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    positions = sorted({0, max(frame_count // 2, 0), max(frame_count - 1, 0)})
    decoded = 0
    for position in positions:
        capture.set(cv2.CAP_PROP_POS_FRAMES, position)
        ok, frame = capture.read()
        if ok and frame is not None and min(frame.shape[:2]) >= 2 and float(frame.std()) >= 1e-3:
            decoded += 1
    capture.release()
    if decoded != len(positions):
        raise RuntimeError(f"评价视频采样帧解码不完整: {path} ({decoded}/{len(positions)})")
    return decoded


def _finite(value: Any, label: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise RuntimeError(f"评价指标不是有限数: {label}={value}")
    return number


def _dlc_error(metrics: dict[str, Any], prefix: str) -> float:
    for key, value in metrics.items():
        normalized = str(key).lower().replace(" ", "")
        if normalized.startswith(prefix.lower()) and "error(px)" in normalized:
            return _finite(value, str(key))
    raise RuntimeError(f"DLC评价缺少{prefix}像素误差: {sorted(metrics)}")


def _metrics(name: str, summary: dict[str, Any]) -> dict[str, float]:
    if name.startswith("yolact_"):
        coco = summary["coco_segmentation"]
        hungarian = summary["hungarian_mask_iou"]
        return {
            "AP50:95": _finite(coco["AP_50_95"], f"{name}.AP50:95"),
            "AP50": _finite(coco["AP_50"], f"{name}.AP50"),
            "matched IoU": _finite(hungarian["mean"], f"{name}.matched_iou"),
        }
    if name.startswith("vistr_"):
        return {
            "matched IoU": _finite(summary["mean_matched_iou"], f"{name}.matched_iou"),
            "Dice": _finite(summary["mean_matched_dice"], f"{name}.dice"),
            "IoU50 recall": _finite(summary["recall_iou50"], f"{name}.iou50"),
        }
    if name == "reid_cross_session":
        return {
            "top1": _finite(summary["top1_accuracy"], "reid.top1"),
            "top3": _finite(summary["top3_accuracy"], "reid.top3"),
        }
    if name == "dlc_public_pose":
        latest = summary["latest_metrics"]
        return {
            "train error px": _dlc_error(latest, "train"),
            "test error px": _dlc_error(latest, "test"),
        }
    raise RuntimeError(f"未知评价名称: {name}")


def _dashboard(evaluations: dict[str, dict[str, Any]], output: Path) -> None:
    rows: list[list[str]] = []
    for name, value in evaluations.items():
        for metric, number in value["metrics"].items():
            rows.append([name, metric, f"{number:.6g}"])
    figure_height = max(4.8, 0.34 * len(rows) + 1.8)
    figure, axis = plt.subplots(figsize=(11.5, figure_height), constrained_layout=True)
    axis.axis("off")
    # 使用ASCII标题，避免无桌面的Linux服务器缺少中文字库时把总览渲染成方框。
    # 代码、JSON和文档仍保留完整中文说明。
    axis.set_title("SBeA Independent Model Evaluation", fontsize=18, weight="bold", pad=18)
    table = axis.table(
        cellText=rows,
        colLabels=["Evaluation", "Metric", "Measured value"],
        colWidths=[0.38, 0.38, 0.2],
        cellLoc="left",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.35)
    for column in range(3):
        table[(0, column)].set_facecolor("#355f8a")
        table[(0, column)].set_text_props(color="white", weight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def audit_model_evaluations(
    *,
    output_root: Path,
    required: Iterable[str] = EVALUATION_NAMES,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """严格验收指定模型评价；所有必需项通过后才写汇总和总览。"""

    names = tuple(dict.fromkeys(map(str, required)))
    unknown = sorted(set(names) - set(EVALUATION_NAMES))
    if not names or unknown:
        raise ValueError(f"无效的评价集合: names={names}, unknown={unknown}")
    evaluation_root = output_root.resolve() / "evaluation"
    evaluations: dict[str, dict[str, Any]] = {}
    for name in names:
        directory = evaluation_root / name
        summary_path = directory / "evaluation_summary.json"
        summary = _load_json(summary_path)
        declared = summary.get("output_files")
        if not isinstance(declared, list) or not declared:
            raise RuntimeError(f"评价没有声明产物: {summary_path}")
        files = [_contained_file(directory, str(value)) for value in declared]
        visual_samples = sum(_decode_visual(path) for path in files)
        if not any(path.suffix.lower() in {".png", ".jpg", ".jpeg", ".mp4", ".avi"} for path in files):
            raise RuntimeError(f"评价没有人可直接检查的图片或视频: {name}")
        evaluations[name] = {
            "summary": str(summary_path),
            "metrics": _metrics(name, summary),
            "declared_output_count": len(files),
            "decoded_visual_sample_count": visual_samples,
        }
    result = {
        "success": True,
        "scope": "independent model evaluations; no downstream 3D/identity/behavior dependency",
        "required_evaluations": list(names),
        "evaluations": evaluations,
    }
    if write_outputs:
        if names != EVALUATION_NAMES:
            raise ValueError("只有完整六项评价才能写最终独立评价汇总")
        evaluation_root.mkdir(parents=True, exist_ok=True)
        dashboard = evaluation_root / "MODEL_EVALUATION_DASHBOARD.png"
        _dashboard(evaluations, dashboard)
        _decode_visual(dashboard)
        result["dashboard"] = str(dashboard)
        report = evaluation_root / "MODEL_EVALUATION_REPORT.json"
        report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
