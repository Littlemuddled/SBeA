#!/usr/bin/env python3
"""验证模型交付清单会记录哈希并拒绝被篡改的权重。"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sbea.config import PipelineConfig
from training.model_delivery import validate_model_manifest, write_model_manifest


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sbea-model-delivery-") as temporary:
        root = Path(temporary)
        stage_root = root / "training" / "reid_model"
        stage_root.mkdir(parents=True)
        weights = stage_root / "best_model_state.pt"
        weights.write_bytes(b"deterministic-test-weights")
        config = PipelineConfig(
            path=root / "config.yaml",
            raw={
                "dataset": {
                    "animal_count": 2,
                    "animal_ids": ["A1", "A2"],
                    "cameras": [{"name": "top"}, {"name": "side"}],
                },
                "training": {"reid": {"image_size": 224}},
            },
        )
        summary = {
            "class_names": ["A1", "A2"],
            "class_to_index": {"A1": 0, "A2": 1},
            "best_val_accuracy": 0.95,
        }
        manifest_path = write_model_manifest(
            config=config,
            model_type="reid",
            stage_root=stage_root,
            summary=summary,
        )
        manifest = validate_model_manifest(manifest_path)
        assert manifest["contract"]["class_names"] == ["A1", "A2"]
        assert len(manifest["artifacts"][0]["sha256"]) == 64

        weights.write_bytes(b"tampered")
        try:
            validate_model_manifest(manifest_path)
        except RuntimeError as error:
            assert "大小变化" in str(error) or "SHA-256" in str(error)
        else:
            raise AssertionError("被篡改的模型权重不应通过清单校验")
    print("MODEL_DELIVERY_TEST_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
