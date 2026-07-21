#!/usr/bin/env python3
"""验证各独立训练门禁，并生成最终公开数据端到端配置。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.config_tools import materialize_selected_e2e


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--template-config", type=Path, required=True)
    parser.add_argument("--output-config", type=Path, required=True)
    parser.add_argument("--provenance-output", type=Path, required=True)
    parser.add_argument("--project-name", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output-stem", required=True)
    parser.add_argument("--yolact-selection-report", type=Path, required=True)
    parser.add_argument("--vistr-selection-report", type=Path, required=True)
    parser.add_argument(
        "--vistr-external-test-report", type=Path,
        help="Python COCA分支valid选模后，在作者公开test上的独立门禁报告",
    )
    parser.add_argument("--dlc-selection-report", type=Path, required=True)
    parser.add_argument("--dlc-quality-report", type=Path, required=True)
    parser.add_argument("--reid-aggregate-report", type=Path)
    parser.add_argument("--reid-quality-report", type=Path)
    parser.add_argument(
        "--reid-final-report",
        type=Path,
        help="valid-only选模后的一次性跨会话ReID最终报告；与旧聚合参数互斥",
    )
    parser.add_argument(
        "--reid-operational-report",
        type=Path,
        help="作者公开ReID权重的来源一致性与同域验证报告；仅用于明确标注的operational baseline",
    )
    parser.add_argument("--ablation-report", type=Path, required=True)
    parser.add_argument("--coca-dataset-root", type=Path, required=True)
    parser.add_argument(
        "--coca-dataset-selection-report", type=Path,
        help="仅用train统计选出Python COCA候选的数据选择报告",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    result = materialize_selected_e2e(
        template_config=args.template_config,
        output_config=args.output_config,
        provenance_output=args.provenance_output,
        project_name=args.project_name,
        output_root=args.output_root,
        cache_root=args.cache_root,
        output_stem=args.output_stem,
        yolact_selection_report=args.yolact_selection_report,
        vistr_selection_report=args.vistr_selection_report,
        vistr_external_test_report=args.vistr_external_test_report,
        dlc_selection_report=args.dlc_selection_report,
        dlc_quality_report=args.dlc_quality_report,
        reid_aggregate_report=args.reid_aggregate_report,
        reid_quality_report=args.reid_quality_report,
        reid_final_report=args.reid_final_report,
        reid_operational_report=args.reid_operational_report,
        ablation_report=args.ablation_report,
        coca_dataset_root=args.coca_dataset_root,
        coca_dataset_selection_report=args.coca_dataset_selection_report,
        device=args.device,
        force=args.force,
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
