#!/usr/bin/env python3
"""PAIR-R24M纯度评价器的快速回归测试，不读取服务器大文件。"""

from __future__ import annotations

import tempfile
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.evaluation.pairr24m_purity import (
    _label_key_from_sample_name,
    _purity_for_cluster,
    lower_purity_histogram,
)


def main() -> int:
    assert _label_key_from_sample_name("A_B_rec1-x_social_struct.mat") == "rec1-x"
    assert _purity_for_cluster(np.asarray([], dtype=np.int64)) == -1.0
    assert _purity_for_cluster(np.asarray([1, 2, 2, 3])) == 0.5
    with tempfile.TemporaryDirectory() as temporary:
        output = Path(temporary)
        edges, mean, std = lower_purity_histogram(
            np.asarray([[0.95, 1.0, -1.0], [0.05, 0.10, 0.15]], dtype=float),
            bin_width=0.05,
        )
        assert edges.shape == (21,)
        assert mean.shape == (20,)
        assert std.shape == (20,)
        assert np.isclose(mean[18], 0.25)
        assert np.isclose(mean[19], 0.25)
        assert np.isclose(mean[1], 1.0 / 6.0)
    print("pairr24m purity regression: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
