#!/usr/bin/env python3
"""DLC checkpoint格式和数值排序的纯CPU回归测试。"""

from __future__ import annotations

import tempfile
from pathlib import Path

from sbea_linux.training.dlc_checkpoint import (
    checkpoint_files,
    checkpoint_provenance,
    sorted_snapshot_prefixes,
)


def main() -> int:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        old = root / "resnet_v1_50.ckpt"
        old.write_bytes(b"old-checkpoint")
        assert checkpoint_files(old) == [old.resolve()]
        assert checkpoint_provenance(old)["format"] == "tensorflow_v1_single_file"

        prefixes = []
        for iteration in (50000, 1000000, 100000):
            prefix = root / f"snapshot-{iteration}"
            Path(str(prefix) + ".index").write_bytes(b"index")
            Path(str(prefix) + ".data-00000-of-00001").write_bytes(b"data")
            Path(str(prefix) + ".meta").write_bytes(b"meta")
            prefixes.append(Path(str(prefix) + ".index"))
        ordered = sorted_snapshot_prefixes(reversed(prefixes))
        assert [path.name for path in ordered] == [
            "snapshot-50000",
            "snapshot-100000",
            "snapshot-1000000",
        ]
        files = checkpoint_files(root / "snapshot-50000", require_meta=True)
        assert len(files) == 3
        broken = root / "snapshot-7"
        Path(str(broken) + ".index").write_bytes(b"index")
        try:
            checkpoint_files(broken)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("Incomplete sharded checkpoint was accepted")
    print("dlc_checkpoint_contract_test=passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

