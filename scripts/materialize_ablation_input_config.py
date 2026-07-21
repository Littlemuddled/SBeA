#!/usr/bin/env python3
"""生成只运行选中VisTR和DLC推理的900帧消融输入配置。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sbea_linux.config_tools.ablation_inputs import materialize_ablation_input_config


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--template-config", type=Path, required=True)
    parser.add_argument("--output-config", type=Path, required=True)
    parser.add_argument("--provenance-output", type=Path, required=True)
    parser.add_argument("--project-name", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output-stem", required=True)
    parser.add_argument("--vistr-selection-report", type=Path, required=True)
    parser.add_argument("--dlc-selection-report", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    result = materialize_ablation_input_config(
        template_config=args.template_config,
        output_config=args.output_config,
        provenance_output=args.provenance_output,
        project_name=args.project_name,
        output_root=args.output_root,
        cache_root=args.cache_root,
        output_stem=args.output_stem,
        vistr_selection_report=args.vistr_selection_report,
        dlc_selection_report=args.dlc_selection_report,
        device=args.device,
        force=args.force,
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

