#!/usr/bin/env python3
"""DLC提前停止的证据不足、停止和继续三类回归。"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from sbea_linux.evaluation.dlc_early_stopping import analyze_dlc_early_stopping


def _summary(path: Path, values: list[tuple[int, float]]) -> None:
    path.write_text(
        json.dumps(
            {
                "success": True,
                "evaluation_method": "deeplabcut.evaluate_network",
                "all_metrics": [
                    {"Training iterations:": iteration, "Test error(px)": value}
                    for iteration, value in values
                ],
            }
        ),
        encoding="utf-8",
    )


def main() -> int:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "evaluation.json"
        _summary(source, [(550000, 5.0), (600000, 4.98), (650000, 4.97)])
        early = analyze_dlc_early_stopping(
            evaluation_summary=source, output_root=root / "early"
        )
        assert early["decision"] == "continue_until_post_lr_evidence"
        assert early["stop_recommended"] is False

        _summary(
            source,
            [(600000, 4.80), (650000, 4.70), (700000, 4.60),
             (750000, 4.62), (800000, 4.64)],
        )
        plateau = analyze_dlc_early_stopping(
            evaluation_summary=source, output_root=root / "plateau"
        )
        assert plateau["plateau_detected"] is True
        assert plateau["stop_recommended"] is True

        _summary(
            source,
            [(650000, 4.8), (700000, 4.7), (750000, 4.5), (800000, 4.3)],
        )
        improving = analyze_dlc_early_stopping(
            evaluation_summary=source, output_root=root / "improving"
        )
        assert improving["plateau_detected"] is False
        assert improving["decision"] == "continue_training"
    print("DLC_EARLY_STOPPING_TEST_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
