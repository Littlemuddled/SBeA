#!/usr/bin/env bash
set -uo pipefail

# 公开作者分割中间结果 + 本轮当前DLC + 作者ReID的下游 operational 链。
# 该脚本明确把外部作者分割标为输入证据，不把它冒充本轮VisTR训练产物。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
CONFIG="${SBEA_OPERATIONAL_CONFIG:-$REPO_ROOT/configs/official_author_seg_current_dlc_operational_e2e_20260720.yaml}"
RUN_TAG="${SBEA_OPERATIONAL_TAG:-20260720}"
OUTPUT_ROOT="${SBEA_OPERATIONAL_OUTPUT_ROOT:-$DATA_ROOT/outputs/official_author_seg_current_dlc_operational_e2e_$RUN_TAG}"
STATUS="$DATA_ROOT/logs/official_author_seg_current_dlc_operational_e2e_${RUN_TAG}.status"
PID_FILE="$DATA_ROOT/logs/official_author_seg_current_dlc_operational_e2e_${RUN_TAG}.pid"
LOG="$DATA_ROOT/logs/official_author_seg_current_dlc_operational_e2e_${RUN_TAG}.log"
MONITOR_ROOT="$OUTPUT_ROOT/monitoring"
MONITOR_STOP="$MONITOR_ROOT/resource_monitor.stop"
MONITOR_STATUS="$MONITOR_ROOT/resource_monitor.status"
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
        --output-dir "$MONITOR_ROOT" >> "$LOG" 2>&1 || final_status=$?
    fi
  fi
  printf '%s\n' "$final_status" > "$STATUS.tmp"
  mv "$STATUS.tmp" "$STATUS"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

cd "$REPO_ROOT"
mkdir -p "$OUTPUT_ROOT" "$MONITOR_ROOT" "$(dirname "$STATUS")"
printf '%s\n' "$$" > "$PID_FILE.tmp"
mv "$PID_FILE.tmp" "$PID_FILE"
rm -f "$STATUS" "$MONITOR_STOP" "$MONITOR_STATUS"
printf 'operational_external_e2e_started=%s config=%s\n' \
  "$(date --iso-8601=seconds)" "$CONFIG" >> "$LOG"

rm -f "$MONITOR_STOP" "$MONITOR_STATUS"
"$PYTHON" scripts/monitor_resources.py \
  --output-csv "$MONITOR_ROOT/resource_samples.csv" \
  --project-root "$OUTPUT_ROOT" --stop-file "$MONITOR_STOP" \
  --completion-status "$MONITOR_STATUS" --interval-seconds 10 >> "$LOG" 2>&1 &
MONITOR_PID=$!

"$PYTHON" scripts/run_pipeline.py --config "$CONFIG" --device cuda:0 >> "$LOG" 2>&1
pipeline_code=$?
printf 'operational_external_pipeline_finished=%s status=%s\n' \
  "$(date --iso-8601=seconds)" "$pipeline_code" >> "$LOG"
if [[ "$pipeline_code" != "0" ]]; then
  exit "$pipeline_code"
fi

# 管道自身完成后停止监控，并汇总完整 pipeline 资源窗口。
touch "$MONITOR_STOP"
wait "$MONITOR_PID"
monitor_code=$?
MONITOR_PID=""
if [[ "$monitor_code" != "0" ]]; then
  exit "$monitor_code"
fi
"$PYTHON" scripts/summarize_resources.py \
  --input-csv "$MONITOR_ROOT/resource_samples.csv" \
  --output-dir "$MONITOR_ROOT" >> "$LOG" 2>&1 || exit $?

"$PYTHON" scripts/validate_visual_outputs.py \
  --output-dir "$OUTPUT_ROOT" \
  --required-stages "preflight,sync_check,reconstruction,identity,quality_report,social_features,behavior_l1,behavior_l2_init,behavior_l2_aca,behavior_map,behavior_consensus" \
  --output-json "$OUTPUT_ROOT/VISUAL_ACCEPTANCE_REPORT.json" >> "$LOG" 2>&1 || exit $?

"$PYTHON" scripts/audit_official_full_e2e.py \
  --config "$CONFIG" --output-root "$OUTPUT_ROOT" >> "$LOG" 2>&1
audit_code=$?
printf 'operational_external_final_audit_finished=%s status=%s report=%s\n' \
  "$(date --iso-8601=seconds)" "$audit_code" \
  "$OUTPUT_ROOT/FINAL_EFFECT_REPORT.json" >> "$LOG"
exit "$audit_code"
