#!/usr/bin/env bash
set -uo pipefail

# 官方train_id.pyd只公开增强结构，具体config_reid.yaml数值未随项目发布。
# 本候选显式登记一组保守数值，并用10倍重复把公开7,200张train的每轮暴露量
# 对齐作者CSV可恢复的72,000张；重复增强不能替代缺失的90%真实视频，报告中必须注明。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
MAX_EPOCHS="${SBEA_REID_AUG_EPOCHS:-15}"
MANIFEST="$DATA_ROOT/data/official_full/prepared/reid_protocols/50cm_temporal_80_20_rebuilt_20260720/manifest.csv"
IMAGENET="$DATA_ROOT/models/backbones/recovered_20260720/efficientnet-b4-6ed6700e.recovered-20260720.pth"
OUTPUT_ROOT="$DATA_ROOT/outputs/experiments/reid_official_aug_repeat10_20260720"
MONITOR_ROOT="$OUTPUT_ROOT/monitoring_e${MAX_EPOCHS}"
LOG="$DATA_ROOT/logs/reid_official_aug_repeat10_e${MAX_EPOCHS}_20260720.log"
STATUS="$DATA_ROOT/logs/reid_official_aug_repeat10_e${MAX_EPOCHS}_20260720.status"
PID_FILE="$DATA_ROOT/logs/reid_official_aug_repeat10_e${MAX_EPOCHS}_20260720.pid"
MONITOR_STOP="$MONITOR_ROOT/resource_monitor.stop"
MONITOR_PID=""

finish() {
  local shell_status=$?
  local final_status="$shell_status"
  if [[ -n "$MONITOR_PID" ]]; then
    touch "$MONITOR_STOP"
    wait "$MONITOR_PID"
    local monitor_code=$?
    MONITOR_PID=""
    if [[ "$monitor_code" != "0" && "$final_status" == "0" ]]; then
      final_status="$monitor_code"
    fi
    if [[ "$monitor_code" == "0" && -s "$MONITOR_ROOT/resource_samples.csv" ]]; then
      "$PYTHON" scripts/summarize_resources.py \
        --input-csv "$MONITOR_ROOT/resource_samples.csv" \
        --output-dir "$MONITOR_ROOT" >> "$LOG" 2>&1
      local summary_code=$?
      if [[ "$summary_code" != "0" && "$final_status" == "0" ]]; then
        final_status="$summary_code"
      fi
    fi
  fi
  printf '%s\n' "$final_status" > "$STATUS.tmp"
  mv "$STATUS.tmp" "$STATUS"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

if [[ ! "$MAX_EPOCHS" =~ ^[0-9]+$ ]] || (( MAX_EPOCHS < 1 )); then
  printf 'invalid_max_epochs=%s\n' "$MAX_EPOCHS" >&2
  exit 3
fi

cd "$REPO_ROOT"
mkdir -p "$OUTPUT_ROOT" "$MONITOR_ROOT" "$(dirname "$STATUS")"
printf '%s\n' "$$" > "$PID_FILE.tmp"
mv "$PID_FILE.tmp" "$PID_FILE"
rm -f "$STATUS" "$MONITOR_STOP" "$MONITOR_ROOT/resource_monitor.status"

for required in "$MANIFEST" "$IMAGENET"; do
  if [[ ! -s "$required" ]]; then
    printf 'missing_reid_aug_input=%s\n' "$required" >> "$LOG"
    exit 3
  fi
done

printf 'reid_aug_started=%s epochs=%s base_train=7200 effective_per_epoch=72000\n' \
  "$(date --iso-8601=seconds)" "$MAX_EPOCHS" >> "$LOG"
"$PYTHON" scripts/monitor_resources.py \
  --output-csv "$MONITOR_ROOT/resource_samples.csv" \
  --project-root "$OUTPUT_ROOT" --stop-file "$MONITOR_STOP" \
  --completion-status "$MONITOR_ROOT/resource_monitor.status" \
  --interval-seconds 10 >> "$LOG" 2>&1 &
MONITOR_PID=$!

mode=(--imagenet-checkpoint "$IMAGENET")
if [[ -s "$OUTPUT_ROOT/last_training_checkpoint.pt" ]]; then
  mode=(--resume-checkpoint "$OUTPUT_ROOT/last_training_checkpoint.pt")
fi

/usr/bin/time -v "$PYTHON" scripts/train_reid.py \
  --manifest "$MANIFEST" --output-dir "$OUTPUT_ROOT" --device cuda:0 \
  --epochs "$MAX_EPOCHS" --batch-size 128 --workers 8 --prefetch-factor 4 \
  --checkpoint-every 5 --learning-rate 0.0005 \
  --backbone-learning-rate 0.00005 --weight-decay 0.0001 \
  --label-smoothing 0 --random-seed 20260720 \
  --amp --channels-last --allow-tf32 --cudnn-benchmark \
  --augmentation-profile official_pyd_structure \
  --random-rotation-degrees 15 \
  --horizontal-flip-probability 0.5 \
  --vertical-flip-probability 0.5 \
  --random-crop-padding 16 --epoch-repeat-factor 10 \
  "${mode[@]}" >> "$LOG" 2>&1 || exit $?

EVALUATION="$OUTPUT_ROOT/evaluation_e${MAX_EPOCHS}"
"$PYTHON" scripts/evaluate_reid_manifest.py \
  --checkpoint "$OUTPUT_ROOT/best_model_state.pt" --manifest "$MANIFEST" \
  --output-root "$EVALUATION" --device cuda:0 --batch-size 128 --workers 8 \
  --split-policy "official-pyd-structure augmentation; public 10-percent temporal valid" \
  >> "$LOG" 2>&1 || exit $?

"$PYTHON" - "$EVALUATION/evaluation_summary.json" \
  "$OUTPUT_ROOT/quality_gate_e${MAX_EPOCHS}.json" <<'PY' >> "$LOG" 2>&1
import json, os, sys
from pathlib import Path

summary_path = Path(sys.argv[1]).resolve()
summary = json.loads(summary_path.read_text())
measured = float(summary["macro_top1_accuracy"])
threshold = 0.8370337477797514
payload = {
    "success": True,
    "quality_passed": measured >= threshold,
    "measured_macro_top1": measured,
    "paper_threshold": threshold,
    "base_public_train_count": 7200,
    "effective_augmented_samples_per_epoch": 72000,
    "missing_real_author_training_fraction": 0.9,
    "official_pyd_structure_recovered": True,
    "official_yaml_values_recovered": False,
    "evaluation_summary": str(summary_path),
}
output = Path(sys.argv[2])
temporary = output.with_suffix(".json.tmp")
temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
os.replace(temporary, output)
print(json.dumps(payload))
raise SystemExit(0 if payload["quality_passed"] else 2)
PY
quality_code=$?
printf 'reid_aug_finished=%s epochs=%s status=%s\n' \
  "$(date --iso-8601=seconds)" "$MAX_EPOCHS" "$quality_code" >> "$LOG"
exit "$quality_code"
