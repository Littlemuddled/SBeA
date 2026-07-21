#!/usr/bin/env python3
"""四路3D消融输入配置物化器的纯文件回归测试。"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import yaml

from sbea_linux.config import ConfigurationError
from sbea_linux.config_tools.ablation_inputs import materialize_ablation_input_config


REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sbea-ablation-input-") as directory:
        root = Path(directory).resolve()
        vistr_checkpoint = root / "vistr.pth"
        vistr_checkpoint.write_bytes(b"vistr")
        vistr_report = root / "vistr_selection.json"
        vistr_report.write_text(
            json.dumps(
                {
                    "success": True,
                    "quality_passed": False,
                    "selected_checkpoint": str(vistr_checkpoint),
                }
            ),
            encoding="utf-8",
        )
        dlc_prefix = root / "snapshot-100"
        for suffix in (".index", ".meta", ".data-00000-of-00001"):
            Path(str(dlc_prefix) + suffix).write_bytes(b"dlc")
        dlc_report = root / "dlc_selection.json"
        dlc_payload = {
            "success": True,
            "external_holdout_used_for_selection": False,
            "selected_checkpoint_prefix": str(dlc_prefix),
        }
        dlc_report.write_text(json.dumps(dlc_payload), encoding="utf-8")
        output_config = root / "ablation.yaml"
        provenance = root / "ablation_provenance.json"
        materialize_ablation_input_config(
            template_config=REPO / "configs" / "official_full_from_initial_e2e.yaml",
            output_config=output_config,
            provenance_output=provenance,
            project_name="ablation-input-test",
            output_root=root / "output",
            cache_root=root / "cache",
            output_stem="rec11-ablation-input-test",
            vistr_selection_report=vistr_report,
            dlc_selection_report=dlc_report,
            validate_config_inputs=False,
        )
        config = yaml.safe_load(output_config.read_text(encoding="utf-8"))
        assert config["pipeline"]["stages"] == [
            "preflight", "sync_check", "segmentation", "pose2d"
        ]
        assert config["training"] == {"enabled": False}
        assert config["models"]["segmentation"]["checkpoint"] == str(vistr_checkpoint)
        assert config["models"]["pose"]["checkpoint_prefix"] == str(dlc_prefix)

        dlc_payload["external_holdout_used_for_selection"] = True
        dlc_report.write_text(json.dumps(dlc_payload), encoding="utf-8")
        try:
            materialize_ablation_input_config(
                template_config=REPO / "configs" / "official_full_from_initial_e2e.yaml",
                output_config=root / "rejected.yaml",
                provenance_output=root / "rejected.json",
                project_name="rejected",
                output_root=root / "rejected-output",
                cache_root=root / "rejected-cache",
                output_stem="rejected",
                vistr_selection_report=vistr_report,
                dlc_selection_report=dlc_report,
                validate_config_inputs=False,
            )
        except ConfigurationError:
            pass
        else:
            raise AssertionError("物化器接受了使用外部相机选模的DLC报告")
    print("ABLATION_INPUT_MATERIALIZATION_TEST_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
