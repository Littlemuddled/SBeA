#!/usr/bin/env python3
"""比较ReID训练、内部验证和跨会话图像域，并输出可视化诊断。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sbea_linux.evaluation.reid_domain_shift import analyze_reid_domain_shift


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--domain", action="append", required=True,
        help="重复传入NAME=/absolute/manifest.csv:SPLIT",
    )
    parser.add_argument("--reference-domain", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--maximum-per-class", type=int, default=30)
    args = parser.parse_args()
    domains: list[tuple[str, Path, str]] = []
    for value in args.domain:
        if "=" not in value or ":" not in value:
            raise ValueError("--domain必须是NAME=/absolute/manifest.csv:SPLIT")
        name, remainder = value.split("=", 1)
        manifest_text, split = remainder.rsplit(":", 1)
        manifest = Path(manifest_text)
        if not name.strip() or not manifest.is_absolute() or split not in {"train", "val"}:
            raise ValueError(f"无效ReID域定义: {value}")
        domains.append((name.strip(), manifest, split))
    report = analyze_reid_domain_shift(
        domains=domains,
        reference_domain=args.reference_domain,
        output_dir=args.output_dir,
        maximum_per_class=args.maximum_per_class,
    )
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

