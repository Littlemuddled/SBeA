#!/usr/bin/env python3
"""可视化契约的正向/负向回归，不依赖公开大数据。"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.visualization import validate_visual_outputs  # noqa: E402


def write_manifest(stage_root: Path, relative: str) -> None:
    visual_root = stage_root / "visualizations"
    visual_root.mkdir(parents=True, exist_ok=True)
    (visual_root / "visualization_manifest.json").write_text(
        json.dumps(
            {
                "success": True,
                "stage": stage_root.name,
                "output_files": [relative],
            }
        ),
        encoding="utf-8",
    )


def expect_runtime_error(function, expected_fragment: str) -> None:
    try:
        function()
    except RuntimeError as error:
        if expected_fragment not in str(error):
            raise AssertionError(f"异常信息不匹配: {error}") from error
    else:
        raise AssertionError(f"预期 RuntimeError: {expected_fragment}")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sbea-visual-contract-") as temporary:
        output_dir = Path(temporary)
        stage_root = output_dir / "stages" / "preflight"
        image_path = stage_root / "visualizations" / "preview.png"
        image_path.parent.mkdir(parents=True, exist_ok=True)

        # 非常量渐变图应通过；尺寸特意足够大，避免仅靠文件头达到字节阈值。
        gradient = np.tile(np.arange(256, dtype=np.uint8), (256, 1))
        color = cv2.merge([gradient, np.flipud(gradient), gradient])
        if not cv2.imwrite(str(image_path), color):
            raise RuntimeError("测试图片写入失败")
        write_manifest(stage_root, "visualizations/preview.png")
        valid = validate_visual_outputs(
            output_dir, required_stages=["preflight"], minimum_bytes=256
        )
        if valid["file_count"] != 1 or valid["image_count"] != 1:
            raise AssertionError(f"有效图片计数错误: {valid}")

        # 空白常量图必须失败，证明验证器不是只看扩展名和文件大小。
        if not cv2.imwrite(str(image_path), np.zeros((256, 256, 3), np.uint8)):
            raise RuntimeError("空白测试图片写入失败")
        expect_runtime_error(
            lambda: validate_visual_outputs(output_dir, minimum_bytes=256),
            "疑似空结果",
        )

        # manifest 的 ../ 不能读取当前 stage 外部的任意用户文件。
        write_manifest(stage_root, "../../outside.png")
        expect_runtime_error(
            lambda: validate_visual_outputs(output_dir, minimum_bytes=1),
            "逃出阶段目录",
        )

        # 必需阶段缺失要明确失败，不能用其他阶段的一张图顶替。
        write_manifest(stage_root, "visualizations/preview.png")
        expect_runtime_error(
            lambda: validate_visual_outputs(
                output_dir, required_stages=["preflight", "sync_check"], minimum_bytes=256,
                minimum_std=0.0,
            ),
            "缺少必需阶段可视化",
        )

    print(
        json.dumps(
            {
                "success": True,
                "valid_media_accepted": True,
                "blank_media_rejected": True,
                "path_escape_rejected": True,
                "missing_stage_rejected": True,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
