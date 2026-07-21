#!/usr/bin/env python3
"""比较当前DLC候选和作者checkpoint在同一外部相机上的结果。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sbea_linux.evaluation.dlc_selection import compare_dlc_holdout_evaluations


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-summary", type=Path, required=True)
    parser.add_argument("--author-summary", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--maximum-candidate-to-author-ratio", type=float, default=1.0)
    parser.add_argument("--paper-reference-error-px", type=float, default=7.44)
    args = parser.parse_args()
    summary = compare_dlc_holdout_evaluations(
        candidate_summary=args.candidate_summary,
        author_summary=args.author_summary,
        output_root=args.output_root,
        maximum_candidate_to_author_ratio=args.maximum_candidate_to_author_ratio,
        paper_reference_error_px=args.paper_reference_error_px,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary["quality_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

