#!/usr/bin/env python3
"""最终带身份3D标准MAT命名、原子复制和冲突拒绝回归。"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.pipeline.stages.inference import (
    _ensure_identity_csv_aliases,
    _ensure_standard_identity_mat,
)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sbea-identity-mat-alias-") as temporary:
        root = Path(temporary)
        compatibility = root / "record-model-id3d.mat"
        standard = root / "record-id3d.mat"
        expected = np.arange(2 * 3 * 4 * 3, dtype=np.float64).reshape(2, 3, 4, 3)
        savemat(compatibility, {"coords3d": expected})

        _ensure_standard_identity_mat(compatibility, standard)
        actual = np.asarray(loadmat(standard)["coords3d"], dtype=np.float64)
        if not np.array_equal(actual, expected) or standard.read_bytes() != compatibility.read_bytes():
            raise AssertionError("Standard identity MAT differs from compatibility output")

        # 内容相同的断点恢复不得重复生成，也不能改变mtime或字节。
        previous = standard.stat().st_mtime_ns
        _ensure_standard_identity_mat(compatibility, standard)
        if standard.stat().st_mtime_ns != previous:
            raise AssertionError("Valid identity MAT alias was unexpectedly rewritten")

        savemat(standard, {"coords3d": expected + 1})
        try:
            _ensure_standard_identity_mat(compatibility, standard)
        except RuntimeError as error:
            if "files differ" not in str(error):
                raise
        else:
            raise AssertionError("Conflicting standard identity MAT was silently overwritten")

        (root / "predid.csv").write_text("0,1\nA1,A2\n", encoding="utf-8")
        (root / "corrpredid.csv").write_text("0,1\nA1,A2\n", encoding="utf-8")
        csv_aliases = _ensure_identity_csv_aliases(root, "record-model")
        assert csv_aliases == [
            "record-model-predid.csv",
            "record-model-corrpredid.csv",
        ]
        for compatibility, alias in zip(
            ("predid.csv", "corrpredid.csv"), csv_aliases
        ):
            if (root / compatibility).read_bytes() != (root / alias).read_bytes():
                raise AssertionError("Prefixed identity CSV differs from compatibility output")
        (root / csv_aliases[0]).write_text("0,1\nA2,A1\n", encoding="utf-8")
        try:
            _ensure_identity_csv_aliases(root, "record-model")
        except RuntimeError as error:
            if "CSV files differ" not in str(error):
                raise
        else:
            raise AssertionError("Conflicting prefixed identity CSV was silently overwritten")

    print(
        json.dumps(
            {
                "success": True,
                "standard_id3d_created": True,
                "mat_values_equal": True,
                "resume_not_rewritten": True,
                "conflicting_alias_rejected": True,
                "prefixed_identity_csvs_created": True,
                "conflicting_csv_alias_rejected": True,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
