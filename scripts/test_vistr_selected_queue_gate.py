#!/usr/bin/env python3
"""验证忠实E2E失败时不会释放下一条Python COCA GPU训练。"""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sbea-vistr-queue-gate-") as temporary:
        data_root = Path(temporary)
        logs = data_root / "logs"
        logs.mkdir(parents=True)
        # 两个状态都预先存在，因此测试不依赖sleep或真实PID。
        (logs / "python_coca_dataset_selection_20260720.status").write_text(
            "0\n", encoding="utf-8"
        )
        (logs / "official_selected_repaired_full_e2e_20260720.status").write_text(
            "3\n", encoding="utf-8"
        )
        environment = os.environ.copy()
        environment.update(
            {
                "SBEA_CODE_ROOT": str(ROOT),
                "SBEA_DATA_ROOT": str(data_root),
            }
        )
        completed = subprocess.run(
            ["bash", str(ROOT / "scripts" / "run_vistr_selected_python_coca_full.sh")],
            cwd=ROOT,
            env=environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
            timeout=10,
        )
        if completed.returncode != 2:
            raise AssertionError(
                f"非零忠实E2E状态没有被严格拒绝: {completed.returncode}\n"
                f"{completed.stdout}"
            )
        status = logs / "vistr_python_coca_selected_dataset_30e_20260720.status"
        if status.read_text(encoding="utf-8").strip() != "2":
            raise AssertionError("Python COCA等待器没有原子保存失败状态2")
        log = logs / "vistr_python_coca_selected_dataset_30e_20260720.log"
        text = log.read_text(encoding="utf-8")
        if "current_repaired_e2e_quality_gate_failed=3" not in text:
            raise AssertionError("等待器日志没有记录被拒绝的上游状态")
        if "vistr_coca_experiment_started=" in text:
            raise AssertionError("忠实E2E失败后仍错误进入Python COCA训练执行器")
    print("VISTR_SELECTED_QUEUE_GATE_OK nonzero_upstream_rejected=1 gpu_training_started=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
