#!/usr/bin/env bash
set -uo pipefail

# 用同一公开manifest各训练1轮，对比FP32与AMP加速；探针产物与正式模型完全隔离。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
MANIFEST="$DATA_ROOT/data/official_full/prepared/reid_protocols/50cm_temporal_80_20_rebuilt_20260720/manifest.csv"
IMAGENET="$DATA_ROOT/models/backbones/recovered_20260720/efficientnet-b4-6ed6700e.recovered-20260720.pth"
OUTPUT_ROOT="$DATA_ROOT/outputs/experiments/reid_acceleration_probe_20260720"
LOG="$DATA_ROOT/logs/reid_acceleration_probe_20260720.log"
STATUS="$DATA_ROOT/logs/reid_acceleration_probe_20260720.status"

finish() {
  local code=$?
  printf '%s\n' "$code" > "$STATUS.tmp"
  mv "$STATUS.tmp" "$STATUS"
}
trap finish EXIT

cd "$REPO_ROOT"
mkdir -p "$OUTPUT_ROOT" "$(dirname "$STATUS")"
rm -f "$STATUS"
printf 'reid_acceleration_probe_started=%s\n' "$(date --iso-8601=seconds)" >> "$LOG"

common=(
  --manifest "$MANIFEST" --device cuda:0 --epochs 1 --batch-size 64 --workers 8
  --prefetch-factor 4 --weight-decay 0.0001 --random-seed 20260719
  --imagenet-checkpoint "$IMAGENET" --learning-rate 0.0001
  --backbone-learning-rate 0.00001 --no-horizontal-flip --label-smoothing 0.1
)

/usr/bin/time -v "$PYTHON" scripts/train_reid.py \
  "${common[@]}" --output-dir "$OUTPUT_ROOT/fp32" >> "$LOG" 2>&1 || exit $?
/usr/bin/time -v "$PYTHON" scripts/train_reid.py \
  "${common[@]}" --output-dir "$OUTPUT_ROOT/amp" \
  --amp --channels-last --allow-tf32 --cudnn-benchmark >> "$LOG" 2>&1 || exit $?

"$PYTHON" - "$OUTPUT_ROOT" "$MANIFEST" >> "$LOG" <<'PY'
import json
import math
import os
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = {}
for name in ("fp32", "amp"):
    summary = json.loads((root / name / "training_summary.json").read_text())
    metrics = summary["final_metrics"]
    values = [metrics[key] for key in ("train_loss", "train_accuracy", "val_loss", "val_accuracy")]
    if not all(math.isfinite(float(value)) for value in values):
        raise RuntimeError(f"{name} probe produced non-finite metrics: {metrics}")
    rows[name] = {
        "elapsed_seconds": summary["elapsed_seconds"],
        "peak_gpu_memory_bytes": summary["peak_gpu_memory_bytes"],
        "final_metrics": metrics,
    }
fp32 = float(rows["fp32"]["elapsed_seconds"])
amp = float(rows["amp"]["elapsed_seconds"])
payload = {
    "success": True,
    "manifest": str(Path(sys.argv[2]).resolve()),
    "rows": rows,
    "amp_speedup": fp32 / amp,
    "selected_mode": "amp" if amp < fp32 else "fp32",
}
path = root / "acceleration_probe_summary.json"
temporary = path.with_suffix(".json.tmp")
temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
os.replace(temporary, path)
print(json.dumps(payload))
PY
printf 'reid_acceleration_probe_finished=%s\n' "$(date --iso-8601=seconds)" >> "$LOG"
