#!/usr/bin/env python3
"""Explicitly migrate a verified external-input manifest to schema v3."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbea_linux.config import ConfigurationError, load_config
from sbea_linux.provenance import (
    configuration_fingerprint,
    external_input_fingerprints,
    external_input_fingerprint_sha256,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--verified", action="store_true",
        help="Required acknowledgement that existing stage outputs were independently verified",
    )
    return parser.parse_args()


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    args = parse_args()
    if not args.verified:
        raise ConfigurationError(
            "Migration requires --verified after independent output validation"
        )
    config = load_config(args.config, check_inputs=True)
    output_dir = args.output_dir or config.output_dir
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ConfigurationError(f"Manifest does not exist: {manifest_path}")
    previous_bytes = manifest_path.read_bytes()
    previous = json.loads(previous_bytes.decode("utf-8"))
    expected_config = configuration_fingerprint(config, args.device)
    if previous.get("config_fingerprint_sha256") != expected_config:
        raise ConfigurationError(
            "Existing manifest does not match the supplied configuration and device"
        )
    fingerprints = external_input_fingerprints(config)
    if not fingerprints:
        raise ConfigurationError("Configuration has no external inputs to migrate")
    backup = output_dir / "manifest.before-input-fingerprints.json"
    if backup.exists() and backup.read_bytes() != previous_bytes:
        raise ConfigurationError(f"Refusing to replace a different backup: {backup}")
    if not backup.exists():
        backup.write_bytes(previous_bytes)
    migrated = dict(previous)
    migrated.update({
        "schema_version": 3,
        "external_input_fingerprint_sha256": external_input_fingerprint_sha256(
            fingerprints
        ),
        "external_input_fingerprints": fingerprints,
        "input_fingerprints_migrated_at": time.time(),
    })
    atomic_json(manifest_path, migrated)
    print(json.dumps({
        "success": True,
        "manifest": str(manifest_path),
        "backup": str(backup),
        "external_input_keys": sorted(fingerprints),
        "consumed_file_count": sum(
            len(value.get("consumed_files", [value]))
            for value in fingerprints.values()
        ),
        "external_input_fingerprint_sha256": migrated[
            "external_input_fingerprint_sha256"
        ],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
