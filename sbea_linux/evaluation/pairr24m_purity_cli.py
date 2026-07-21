"""PAIR-R24M 论文纯度评价命令行入口。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sbea_linux.evaluation.pairr24m_purity import evaluate_pairr24m_purity


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="复现SBeA论文Fig.4的PAIR-R24M聚类纯度统计")
    parser.add_argument("--data-sample-cell", required=True, type=Path)
    parser.add_argument("--social-labels-dir", required=True, type=Path)
    parser.add_argument("--sub-social-labels-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source-data-xlsx", type=Path, default=None)
    parser.add_argument("--label-stride", type=int, default=4)
    parser.add_argument("--histogram-bin-width", type=float, default=0.05)
    parser.add_argument("--high-purity-threshold", type=float, default=0.95)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = evaluate_pairr24m_purity(
        data_sample_cell_path=args.data_sample_cell,
        social_labels_dir=args.social_labels_dir,
        sub_social_labels_dir=args.sub_social_labels_dir,
        output_dir=args.output_dir,
        source_data_xlsx=args.source_data_xlsx,
        label_stride=args.label_stride,
        lower_histogram_bin_width=args.histogram_bin_width,
        lower_high_purity_threshold=args.high_purity_threshold,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report.get("source_data_xlsx") and not report["source_data_xlsx"]["exact_match"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

