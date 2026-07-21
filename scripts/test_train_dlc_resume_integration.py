#!/usr/bin/env python3
"""不启动TensorFlow图，验证train_dlc临时计划改写、摘要和原配置恢复。"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _checkpoint(prefix: Path) -> None:
    for suffix in (".index", ".meta", ".data-00000-of-00001"):
        Path(str(prefix) + suffix).write_bytes((prefix.name + suffix).encode())


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sbea-dlc-resume-") as directory:
        project = Path(directory).resolve()
        config = project / "config.yaml"
        config.write_text("Task: fixture\n", encoding="utf-8")
        train_root = project / "dlc-models" / "iteration-0" / "model" / "train"
        train_root.mkdir(parents=True)
        resume = train_root / "snapshot-600000"
        _checkpoint(resume)
        pose_config = train_root / "pose_cfg.yaml"
        original_payload = {
            "init_weights": "/models/resnet_v1_50.ckpt",
            "multi_step": [
                [0.005, 10_000],
                [0.02, 430_000],
                [0.002, 730_000],
                [0.001, 1_030_000],
            ],
            "snapshot_prefix": str(train_root / "snapshot"),
        }
        original_text = yaml.safe_dump(original_payload, sort_keys=False)
        pose_config.write_text(original_text, encoding="utf-8")
        observed: dict[str, object] = {}

        def fake_train_network(config_path: str, **kwargs: object) -> None:
            assert Path(config_path) == config
            temporary = yaml.safe_load(pose_config.read_text(encoding="utf-8"))
            observed["init_weights"] = temporary["init_weights"]
            observed["multi_step"] = temporary["multi_step"]
            observed["maxiters"] = kwargs["maxiters"]
            _checkpoint(train_root / "snapshot-1030000")

        fake_tensorflow = SimpleNamespace(
            config=SimpleNamespace(
                list_physical_devices=lambda kind: [SimpleNamespace(name="GPU:0")]
                if kind == "GPU"
                else []
            )
        )
        fake_deeplabcut = SimpleNamespace(train_network=fake_train_network)
        old_tensorflow = sys.modules.get("tensorflow")
        old_deeplabcut = sys.modules.get("deeplabcut")
        old_argv = sys.argv
        sys.modules["tensorflow"] = fake_tensorflow
        sys.modules["deeplabcut"] = fake_deeplabcut
        try:
            spec = importlib.util.spec_from_file_location(
                "sbea_test_train_dlc", ROOT / "scripts" / "train_dlc.py"
            )
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            sys.argv = [
                "train_dlc.py",
                "--config",
                str(config),
                "--resume-checkpoint-prefix",
                str(resume),
                "--max-iterations",
                "1030000",
                "--display-iterations",
                "1000",
                "--save-iterations",
                "50000",
                "--gpu",
                "0",
            ]
            assert module.main() == 0
        finally:
            sys.argv = old_argv
            if old_tensorflow is None:
                sys.modules.pop("tensorflow", None)
            else:
                sys.modules["tensorflow"] = old_tensorflow
            if old_deeplabcut is None:
                sys.modules.pop("deeplabcut", None)
            else:
                sys.modules["deeplabcut"] = old_deeplabcut

        assert observed == {
            "init_weights": str(resume),
            "multi_step": [[0.002, 130_000], [0.001, 430_000]],
            "maxiters": 1_030_000,
        }
        assert pose_config.read_text(encoding="utf-8") == original_text
        assert not pose_config.with_name(
            pose_config.name + ".sbea-resume-backup"
        ).exists()
        summary = json.loads(
            (project / "sbea_dlc_training_summary.json").read_text(encoding="utf-8")
        )
        assert summary["success"] is True
        assert summary["latest_snapshot"].endswith("snapshot-1030000")
        assert summary["learning_rate_schedule"]["resume_iteration"] == 600_000
        assert summary["learning_rate_schedule"]["effective_absolute_multi_step"] == [
            [0.002, 730_000],
            [0.001, 1_030_000],
        ]
    print("TRAIN_DLC_RESUME_INTEGRATION_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

