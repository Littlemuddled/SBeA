#!/usr/bin/env bash
set -uo pipefail

# 用真实公开manifest验证：AMP只用于反向训练，best选模必须与独立FP32部署评价一致。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
MANIFEST="$DATA_ROOT/data/official_full/prepared/reid_protocols/50cm_temporal_80_20_rebuilt_20260720/manifest.csv"
IMAGENET="$DATA_ROOT/models/backbones/recovered_20260720/efficientnet-b4-6ed6700e.recovered-20260720.pth"
OUTPUT_ROOT="$DATA_ROOT/outputs/regression/reid_fp32_selection_contract_probe_20260720"
LOG="$DATA_ROOT/logs/reid_fp32_selection_contract_probe_20260720.log"
STATUS="$DATA_ROOT/logs/reid_fp32_selection_contract_probe_20260720.status"

finish() {
  local code=$?
  printf '%s\n' "$code" > "$STATUS.tmp"
  mv "$STATUS.tmp" "$STATUS"
}
trap finish EXIT

cd "$REPO_ROOT"
mkdir -p "$OUTPUT_ROOT/training" "$OUTPUT_ROOT/evaluation" "$(dirname "$STATUS")"
rm -f "$STATUS"
printf 'reid_fp32_selection_probe_started=%s\n' "$(date --iso-8601=seconds)" >> "$LOG"
/usr/bin/time -v "$PYTHON" scripts/train_reid.py \
  --manifest "$MANIFEST" --output-dir "$OUTPUT_ROOT/training" --device cuda:0 \
  --epochs 1 --batch-size 64 --workers 8 --prefetch-factor 4 \
  --checkpoint-every 1 --learning-rate 0.0001 --backbone-learning-rate 0.00001 \
  --weight-decay 0.0001 --label-smoothing 0.1 --no-horizontal-flip \
  --random-seed 20260720 --imagenet-checkpoint "$IMAGENET" \
  --amp --channels-last --allow-tf32 --cudnn-benchmark >> "$LOG" 2>&1 || exit $?

"$PYTHON" scripts/evaluate_reid_manifest.py \
  --checkpoint "$OUTPUT_ROOT/training/best_model_state.pt" \
  --manifest "$MANIFEST" --output-root "$OUTPUT_ROOT/evaluation" \
  --device cuda:0 --batch-size 64 --workers 8 \
  --split-policy "FP32 deployment consistency probe" >> "$LOG" 2>&1 || exit $?

"$PYTHON" - "$OUTPUT_ROOT" >> "$LOG" 2>&1 <<'PY'
import json
import os
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
training = json.loads((root / "training" / "training_summary.json").read_text())
evaluation = json.loads((root / "evaluation" / "evaluation_summary.json").read_text())
internal = float(training["best_val_accuracy"])
external = float(evaluation["top1_accuracy"])
payload = {
    "success": True,
    "quality_passed": (
        internal == external
        and training.get("selection_inference_contract")
        == "fp32_contiguous_deployment_v1"
    ),
    "training_best_val_accuracy": internal,
    "external_fp32_top1_accuracy": external,
    "absolute_difference": abs(internal - external),
    "selection_inference_contract": training.get("selection_inference_contract"),
    "training_summary": str(root / "training" / "training_summary.json"),
    "evaluation_summary": str(root / "evaluation" / "evaluation_summary.json"),
}
output = root / "precision_contract_gate.json"
temporary = output.with_suffix(".json.tmp")
temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
os.replace(temporary, output)
print(json.dumps(payload))
raise SystemExit(0 if payload["quality_passed"] else 2)
PY
gate_code=$?
printf 'reid_fp32_selection_probe_finished=%s status=%s\n' \
  "$(date --iso-8601=seconds)" "$gate_code" >> "$LOG"
exit "$gate_code"
