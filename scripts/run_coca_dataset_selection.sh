#!/usr/bin/env bash
set -uo pipefail

# 等待两个会话级背景COCA候选完成，只用train分布选择后续VisTR训练输入。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
AUTHOR_ROOT="$DATA_ROOT/data/official_full/extracted/SM_fig1_data/SBM-VIS-VIStR-12"
RETRY2_ROOT="$DATA_ROOT/outputs/experiments/python_coca_selected70k_full_20260720_retry2"
RETRY3_ROOT="$DATA_ROOT/outputs/experiments/python_coca_selected70k_full_20260720_retry3"
RETRY2_STATUS="$DATA_ROOT/logs/python_coca_selected70k_full_20260720_retry2.status"
RETRY2_PID="$DATA_ROOT/logs/python_coca_selected70k_full_20260720_retry2.pid"
RETRY3_STATUS="$DATA_ROOT/logs/python_coca_selected70k_full_20260720_retry3.status"
RETRY3_PID="$DATA_ROOT/logs/python_coca_selected70k_full_20260720_retry3.pid"
OUTPUT_ROOT="$DATA_ROOT/outputs/experiments/python_coca_dataset_selection_20260720"
LOG="$DATA_ROOT/logs/python_coca_dataset_selection_20260720.log"
STATUS="$DATA_ROOT/logs/python_coca_dataset_selection_20260720.status"
PID_FILE="$DATA_ROOT/logs/python_coca_dataset_selection_20260720.pid"

finish() {
  local code=$?
  printf '%s\n' "$code" > "$STATUS.tmp"
  mv "$STATUS.tmp" "$STATUS"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

wait_for_status() {
  local name="$1"
  local status_path="$2"
  local pid_path="$3"
  while [[ ! -s "$status_path" ]]; do
    if [[ ! -s "$pid_path" ]]; then
      printf 'missing_candidate_pid name=%s path=%s\n' "$name" "$pid_path" >> "$LOG"
      return 3
    fi
    local candidate_pid
    candidate_pid="$(tr -d '[:space:]' < "$pid_path")"
    if [[ ! "$candidate_pid" =~ ^[0-9]+$ ]] || ! kill -0 "$candidate_pid" 2>/dev/null; then
      printf 'candidate_disappeared_without_status name=%s pid=%s\n' \
        "$name" "$candidate_pid" >> "$LOG"
      return 3
    fi
    sleep 15
  done
  local code
  code="$(tr -d '[:space:]' < "$status_path")"
  printf 'candidate_observed name=%s status=%s time=%s\n' \
    "$name" "$code" "$(date --iso-8601=seconds)" >> "$LOG"
  if [[ "$code" != "0" ]]; then
    return 2
  fi
}

cd "$REPO_ROOT"
mkdir -p "$OUTPUT_ROOT" "$(dirname "$STATUS")"
rm -f "$STATUS"
printf '%s\n' "$$" > "$PID_FILE"
printf 'coca_selection_wait_started=%s\n' "$(date --iso-8601=seconds)" >> "$LOG"
wait_for_status "retry2" "$RETRY2_STATUS" "$RETRY2_PID" || exit $?
wait_for_status "retry3" "$RETRY3_STATUS" "$RETRY3_PID" || exit $?

/usr/bin/time -v "$PYTHON" scripts/select_coca_dataset.py \
  --candidate "visible05=$RETRY2_ROOT" \
  --candidate "visible10=$RETRY3_ROOT" \
  --author-root "$AUTHOR_ROOT" --output-root "$OUTPUT_ROOT" >> "$LOG" 2>&1
code=$?
printf 'coca_selection_finished=%s status=%s\n' \
  "$(date --iso-8601=seconds)" "$code" >> "$LOG"
exit "$code"
