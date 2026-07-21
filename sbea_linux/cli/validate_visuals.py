"""独立解码检查 SBeA 各阶段生成的图片、视频和 manifest。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sbea_linux.visualization import validate_visual_outputs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析可视化验收参数。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--required-stages", help="逗号分隔的必需阶段")
    parser.add_argument("--minimum-bytes", type=int, default=1024)
    parser.add_argument("--minimum-std", type=float, default=1.0)
    parser.add_argument("--output-json", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """解码所有媒体并返回紧凑 JSON 摘要。"""

    args = parse_args(argv)
    try:
        required = (
            [value.strip() for value in args.required_stages.split(",") if value.strip()]
            if args.required_stages
            else None
        )
        summary = validate_visual_outputs(
            args.output_dir,
            required_stages=required,
            minimum_bytes=args.minimum_bytes,
            minimum_std=args.minimum_std,
            output_json=args.output_json,
        )
        compact = {
            key: summary[key]
            for key in (
                "success",
                "output_dir",
                "stage_count",
                "file_count",
                "image_count",
                "video_count",
                "minimum_bytes_observed",
            )
        }
        print(json.dumps(compact, ensure_ascii=False))
        return 0
    except (RuntimeError, ValueError, OSError, json.JSONDecodeError) as error:
        print(f"visual validation failed: {error}", file=sys.stderr)
        return 2

