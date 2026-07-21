#!/usr/bin/env bash
set -Eeuo pipefail

# 独立评估通过后，用禁止skip的正常入口复核整链并重新生成最终效果报告。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
CONDA_BIN="${CONDA_BIN:-/home/miniconda3/bin/conda}"
EVALUATE_STATUS="${SBEA_EVALUATE_STATUS:-$DATA_ROOT/logs/official_full_evaluate_20260718.status}"
STATUS="${SBEA_FINALIZE_STATUS:-$DATA_ROOT/logs/official_full_finalize_20260718.status}"
CONFIG="$REPO_ROOT/configs/official_full_from_initial_e2e.yaml"
OUTPUT_ROOT="$DATA_ROOT/outputs/official_full_from_initial_e2e_20260718"
RESOURCE_STOP_FILE="${SBEA_RESOURCE_STOP_FILE:-$DATA_ROOT/logs/official_full_resource_20260718.stop}"
RESOURCE_STATUS="${SBEA_RESOURCE_STATUS:-$DATA_ROOT/logs/official_full_resource_20260718.status}"
RESOURCE_CSV="${SBEA_RESOURCE_CSV:-$OUTPUT_ROOT/monitoring/resource_samples.csv}"

finish() {
  local code=$?
  printf '%s\n' "$code" > "$STATUS"
}
trap finish EXIT

cd "$REPO_ROOT"
printf 'waiting_for_independent_evaluation=%s\n' "$EVALUATE_STATUS"
while [[ ! -f "$EVALUATE_STATUS" ]] || [[ "$(<"$EVALUATE_STATUS")" != "0" ]]; do
  if [[ -f "$EVALUATE_STATUS" ]] && [[ "$(<"$EVALUATE_STATUS")" != "0" ]]; then
    printf 'independent_evaluation_failed_status=%s\n' "$(<"$EVALUATE_STATUS")" >&2
    exit 2
  fi
  sleep 60
done

printf 'final_strict_resume_started=%s\n' "$(date --iso-8601=seconds)"
"$CONDA_BIN" run --no-capture-output -n sbea \
  python scripts/run_pipeline.py \
  --config "$CONFIG" \
  --device cuda:0
"$CONDA_BIN" run --no-capture-output -n sbea \
  python scripts/validate_visual_outputs.py \
  --output-dir "$OUTPUT_ROOT"
# 最终审计前通知只读采样器写完最后一行；等待状态而不是结束该进程。
touch "$RESOURCE_STOP_FILE"
for _ in $(seq 1 120); do
  if [[ -f "$RESOURCE_STATUS" ]] && [[ "$(<"$RESOURCE_STATUS")" == "0" ]]; then
    break
  fi
  sleep 1
done
if [[ ! -f "$RESOURCE_STATUS" ]] || [[ "$(<"$RESOURCE_STATUS")" != "0" ]]; then
  printf 'resource_monitor_did_not_finish=%s\n' "$RESOURCE_STATUS" >&2
  exit 3
fi
"$CONDA_BIN" run --no-capture-output -n sbea \
  python scripts/summarize_resources.py \
  --input-csv "$RESOURCE_CSV" \
  --output-dir "$OUTPUT_ROOT/monitoring"
"$CONDA_BIN" run --no-capture-output -n sbea \
  python scripts/audit_official_full_e2e.py \
  --config "$CONFIG" \
  --output-root "$OUTPUT_ROOT"
printf 'final_strict_resume_finished=%s\n' "$(date --iso-8601=seconds)"
