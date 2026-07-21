#!/usr/bin/env bash
set -Eeuo pipefail

# 资源采样器的失败路径收尾守护。成功路径由 finalizer 主动收尾；若训练、评估或
# finalizer 提前失败，本脚本仍通知只读采样器写完 CSV，并生成失败前资源汇总。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
CONDA_BIN="${CONDA_BIN:-/home/miniconda3/bin/conda}"
FINAL_STATUS="${SBEA_FINALIZE_STATUS:-$DATA_ROOT/logs/official_full_finalize_20260718.status}"
RESOURCE_STOP_FILE="${SBEA_RESOURCE_STOP_FILE:-$DATA_ROOT/logs/official_full_resource_20260718.stop}"
RESOURCE_STATUS="${SBEA_RESOURCE_STATUS:-$DATA_ROOT/logs/official_full_resource_20260718.status}"
RESOURCE_CSV="${SBEA_RESOURCE_CSV:-$DATA_ROOT/outputs/official_full_from_initial_e2e_20260718/monitoring/resource_samples.csv}"
OUTPUT_DIR="${SBEA_RESOURCE_OUTPUT_DIR:-$DATA_ROOT/outputs/official_full_from_initial_e2e_20260718/monitoring}"
STATUS="${SBEA_RESOURCE_WATCHDOG_STATUS:-$DATA_ROOT/logs/official_full_resource_watchdog_20260718.status}"

finish() {
  local code=$?
  printf '%s\n' "$code" > "$STATUS"
}
trap finish EXIT

cd "$REPO_ROOT"
while [[ ! -f "$FINAL_STATUS" ]]; do
  sleep 60
done
final_code="$(<"$FINAL_STATUS")"
if [[ "$final_code" != "0" ]]; then
  printf 'upstream_failed_status=%s; closing_resource_monitor\n' "$final_code"
  touch "$RESOURCE_STOP_FILE"
fi

# 成功和失败路径都要求采样器明确完成，不根据 CSV 存在性伪造状态。
for _ in $(seq 1 180); do
  if [[ -f "$RESOURCE_STATUS" ]] && [[ "$(<"$RESOURCE_STATUS")" == "0" ]]; then
    break
  fi
  sleep 1
done
if [[ ! -f "$RESOURCE_STATUS" ]] || [[ "$(<"$RESOURCE_STATUS")" != "0" ]]; then
  printf 'resource_monitor_did_not_finish=%s\n' "$RESOURCE_STATUS" >&2
  exit 3
fi

if [[ ! -s "$OUTPUT_DIR/resource_summary.json" ]]; then
  "$CONDA_BIN" run --no-capture-output -n sbea \
    python scripts/summarize_resources.py \
    --input-csv "$RESOURCE_CSV" \
    --output-dir "$OUTPUT_DIR"
fi
printf 'resource_watchdog_finished=%s upstream_status=%s\n' \
  "$(date --iso-8601=seconds)" "$final_code"
