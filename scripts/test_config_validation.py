#!/usr/bin/env python3
"""Regression checks for strict configuration-key validation."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.config import ConfigurationError, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path,
        default=ROOT / "configs" / "custom_dataset.example.yaml",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_config(args.config, check_inputs=False)
    payload = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    payload["identity"]["temporal_candidate_limit"] = 128
    with tempfile.TemporaryDirectory(prefix="sbea-config-validation-") as temporary:
        changed = Path(temporary) / "unknown_identity_key.yaml"
        changed.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        try:
            load_config(changed, check_inputs=False)
        except ConfigurationError as error:
            message = str(error)
        else:
            raise AssertionError("Unknown identity key was silently accepted")
    expected = "Unknown identity keys: temporal_candidate_limit"
    if message != expected:
        raise AssertionError(f"Unexpected validation message: {message!r}")
    bypass = subprocess.run(
        [
            sys.executable, str(ROOT / "scripts" / "run_pipeline.py"),
            "--config", str(args.config), "--skip-input-existence-check",
        ],
        cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    bypass_message = "--skip-input-existence-check is only allowed with --validate-only"
    if bypass.returncode != 2 or bypass_message not in bypass.stdout:
        raise AssertionError(f"Unsafe input-check bypass was not rejected:\n{bypass.stdout}")
    print(json.dumps({
        "success": True,
        "valid_config_accepted": True,
        "unknown_identity_key_rejected": True,
        "unsafe_input_check_bypass_rejected": True,
        "message": message,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
