"""可视化模块共用的原子写入、颜色和画布工具。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import cv2
import matplotlib
import numpy as np

# 服务器没有图形桌面，必须在导入 pyplot 前固定无窗口后端。
matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


VISUAL_SUFFIXES = {".png", ".jpg", ".jpeg", ".mp4", ".avi"}


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    """先写临时文件再替换，避免任务中断留下半个 JSON。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def save_figure(figure: plt.Figure, path: Path, dpi: int = 150) -> None:
    """原子保存 Matplotlib 图片，并检查结果不为空。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp" + path.suffix)
    figure.savefig(temporary, dpi=dpi, bbox_inches="tight")
    plt.close(figure)
    if not temporary.is_file() or temporary.stat().st_size == 0:
        raise RuntimeError(f"可视化图片写入失败: {temporary}")
    temporary.replace(path)


def bgr_color(index: int) -> tuple[int, int, int]:
    """返回在深浅背景上都容易区分的稳定 BGR 颜色。"""

    palette = (
        (65, 105, 225),
        (60, 179, 113),
        (0, 165, 255),
        (211, 85, 186),
        (255, 191, 0),
        (80, 127, 255),
        (180, 105, 255),
        (238, 130, 238),
    )
    return palette[index % len(palette)]


def rgb_color(index: int) -> tuple[float, float, float]:
    b, g, r = bgr_color(index)
    return r / 255.0, g / 255.0, b / 255.0


def open_video_writer(
    path: Path, fps: float, size: tuple[int, int]
) -> tuple[cv2.VideoWriter, Path]:
    """创建 MP4 临时文件；调用者完成后必须执行 finish_video_writer。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.mp4")
    writer = cv2.VideoWriter(
        str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), size
    )
    if not writer.isOpened():
        raise RuntimeError(f"无法创建视频编码器: {temporary}")
    return writer, temporary


def finish_video_writer(
    writer: cv2.VideoWriter, temporary: Path, target: Path
) -> None:
    writer.release()
    if not temporary.is_file() or temporary.stat().st_size == 0:
        raise RuntimeError(f"可视化视频写入失败: {temporary}")
    temporary.replace(target)


def normalize_points_to_canvas(
    points_xy: np.ndarray,
    width: int,
    height: int,
    padding: int = 50,
    limits: tuple[float, float, float, float] | None = None,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """把世界坐标的二维点线性映射到 OpenCV 画布。

    limits 在整段视频中复用，防止每帧自动缩放造成骨架视觉抖动。
    """

    values = np.asarray(points_xy, dtype=np.float64)
    finite = np.isfinite(values).all(axis=-1)
    if not finite.any():
        raise ValueError("二维坐标没有有限点，无法生成可视化")
    if limits is None:
        x = values[..., 0][finite]
        y = values[..., 1][finite]
        x0, x1 = float(x.min()), float(x.max())
        y0, y1 = float(y.min()), float(y.max())
        # 常量轴也保留可见范围，避免除零。
        if x1 <= x0:
            x0, x1 = x0 - 0.5, x1 + 0.5
        if y1 <= y0:
            y0, y1 = y0 - 0.5, y1 + 0.5
        margin_x = 0.05 * (x1 - x0)
        margin_y = 0.05 * (y1 - y0)
        limits = (x0 - margin_x, x1 + margin_x, y0 - margin_y, y1 + margin_y)
    x0, x1, y0, y1 = limits
    mapped = np.full(values.shape, np.nan, dtype=np.float64)
    mapped[..., 0] = padding + (values[..., 0] - x0) / (x1 - x0) * (
        width - 2 * padding
    )
    # 图像 y 向下，世界坐标 y 向上，因此这里翻转。
    mapped[..., 1] = height - padding - (values[..., 1] - y0) / (y1 - y0) * (
        height - 2 * padding
    )
    return mapped, limits


def contact_sheet(
    images: Iterable[np.ndarray], labels: Iterable[str], cell_width: int = 480
) -> np.ndarray:
    """把任意尺寸的 BGR 图片缩放后拼成带标题的网格。"""

    pairs = list(zip(images, labels))
    if not pairs:
        raise ValueError("contact sheet 至少需要一张图片")
    columns = min(2, len(pairs))
    rows = (len(pairs) + columns - 1) // columns
    cell_height = int(cell_width * 0.75) + 42
    canvas = np.full((rows * cell_height, columns * cell_width, 3), 245, np.uint8)
    for index, (image, label) in enumerate(pairs):
        if image is None or image.size == 0:
            raise ValueError(f"contact sheet 第 {index} 张图片为空")
        row, column = divmod(index, columns)
        available_height = cell_height - 42
        scale = min(cell_width / image.shape[1], available_height / image.shape[0])
        resized = cv2.resize(
            image,
            (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))),
        )
        x0 = column * cell_width + (cell_width - resized.shape[1]) // 2
        y0 = row * cell_height + 36 + (available_height - resized.shape[0]) // 2
        canvas[y0 : y0 + resized.shape[0], x0 : x0 + resized.shape[1]] = resized
        cv2.putText(
            canvas,
            str(label),
            (column * cell_width + 12, row * cell_height + 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (25, 25, 25),
            2,
            cv2.LINE_AA,
        )
    return canvas


def assert_visual_files(paths: list[Path]) -> None:
    """阶段成功前的硬门禁：至少有一个非空、格式明确的图片或视频。"""

    if not paths:
        raise RuntimeError("阶段没有声明任何人类可读的图片或视频")
    for path in paths:
        if path.suffix.lower() not in VISUAL_SUFFIXES:
            raise RuntimeError(f"不支持的可视化文件格式: {path}")
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"可视化文件缺失或为空: {path}")
