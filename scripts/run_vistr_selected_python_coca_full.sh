#!/usr/bin/env bash
set -uo pipefail

# 等待train-only COCA选择和当前完整GPU链结束，再启动选中数据的VisTR正式训练。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
SELECTION_STATUS="$DATA_ROOT/logs/python_coca_dataset_selection_20260720.status"
SELECTION_PID="$DATA_ROOT/logs/python_coca_dataset_selection_20260720.pid"
SELECTION_ROOT="$DATA_ROOT/outputs/experiments/python_coca_dataset_selection_20260720"
SELECTION_REPORT="$SELECTION_ROOT/coca_dataset_selection_report.json"
SELECTED_ROOT_FILE="$SELECTION_ROOT/selected_dataset_root.txt"
GPU_UPSTREAM_STATUS="$DATA_ROOT/logs/official_selected_repaired_full_e2e_20260720.status"
GPU_UPSTREAM_PID="$DATA_ROOT/logs/official_selected_repaired_full_e2e_20260720.pid"
RUN_TAG="selected_dataset_30e_20260720"
LOG="$DATA_ROOT/logs/vistr_python_coca_$RUN_TAG.log"
STATUS="$DATA_ROOT/logs/vistr_python_coca_$RUN_TAG.status"
PID_FILE="$DATA_ROOT/logs/vistr_python_coca_$RUN_TAG.pid"

finish_waiter() {
  local code=$?
  printf '%s\n' "$code" > "$STATUS.tmp"
  mv "$STATUS.tmp" "$STATUS"
}
trap finish_waiter EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

wait_for_status() {
  local name="$1"
  local status_path="$2"
  local pid_path="$3"
  while [[ ! -s "$status_path" ]]; do
    if [[ ! -s "$pid_path" ]]; then
      printf 'missing_upstream_pid name=%s path=%s\n' "$name" "$pid_path" >> "$LOG"
      return 3
    fi
    local upstream_pid
    upstream_pid="$(tr -d '[:space:]' < "$pid_path")"
    if [[ ! "$upstream_pid" =~ ^[0-9]+$ ]] || ! kill -0 "$upstream_pid" 2>/dev/null; then
      printf 'upstream_disappeared_without_status name=%s pid=%s\n' \
        "$name" "$upstream_pid" >> "$LOG"
      return 3
    fi
    sleep 30
  done
  printf 'upstream_observed name=%s status=%s time=%s\n' \
    "$name" "$(tr -d '[:space:]' < "$status_path")" \
    "$(date --iso-8601=seconds)" >> "$LOG"
}

cd "$REPO_ROOT"
mkdir -p "$(dirname "$STATUS")"
rm -f "$STATUS"
printf '%s\n' "$$" > "$PID_FILE"
printf 'selected_coca_vistr_wait_started=%s\n' "$(date --iso-8601=seconds)" >> "$LOG"
wait_for_status "coca_selection" "$SELECTION_STATUS" "$SELECTION_PID" || exit $?
if [[ "$(tr -d '[:space:]' < "$SELECTION_STATUS")" != "0" ]]; then
  printf 'coca_selection_failed=%s\n' "$(cat "$SELECTION_STATUS")" >> "$LOG"
  exit 2
fi
wait_for_status "current_repaired_e2e" \
  "$GPU_UPSTREAM_STATUS" "$GPU_UPSTREAM_PID" || exit $?
gpu_upstream_code="$(tr -d '[:space:]' < "$GPU_UPSTREAM_STATUS")"
if [[ "$gpu_upstream_code" != "0" ]]; then
  printf 'current_repaired_e2e_quality_gate_failed=%s\n' \
    "$gpu_upstream_code" >> "$LOG"
  exit 2
fi

if [[ ! -s "$SELECTED_ROOT_FILE" || ! -s "$SELECTION_REPORT" ]]; then
  printf 'missing_coca_selection_outputs root=%s report=%s\n' \
    "$SELECTED_ROOT_FILE" "$SELECTION_REPORT" >> "$LOG"
  exit 3
fi
selected_root="$(tr -d '\r\n' < "$SELECTED_ROOT_FILE")"
if [[ -z "$selected_root" || ! -d "$selected_root" ]]; then
  printf 'invalid_selected_coca_root=%s\n' "$selected_root" >> "$LOG"
  exit 3
fi

# 交给通用执行器后移除等待器trap；exec保持同一PID，所有最终状态由执行器原子写入。
trap - EXIT TERM INT
exec env \
  SBEA_VISTR_COCA_DATASET_ROOT="$selected_root" \
  SBEA_VISTR_COCA_RUN_TAG="$RUN_TAG" \
  SBEA_VISTR_COCA_SELECTION_REPORT="$SELECTION_REPORT" \
  bash scripts/run_vistr_coca_experiment.sh
