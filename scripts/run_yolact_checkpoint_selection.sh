#!/usr/bin/env bash
set -uo pipefail

# 等待YOLACT长训练自然结束后，自动执行valid-only逐checkpoint选优。这个守护任务等待时
# 不占GPU；只有训练状态明确为0才启动评价，训练失败或进程异常消失都会非零退出。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
TRAIN_ROOT="${SBEA_YOLACT_OUTPUT_ROOT:-$DATA_ROOT/outputs/experiments/yolact_full_100k_20260718}"
TRAIN_STATUS="${SBEA_YOLACT_STATUS:-$DATA_ROOT/logs/yolact_full_100k_20260718.status}"
TRAIN_PID_FILE="${SBEA_YOLACT_PID_FILE:-$DATA_ROOT/logs/yolact_full_100k_20260718.pid}"
DATASET_ROOT="${SBEA_YOLACT_DATASET_ROOT:-$DATA_ROOT/data/official_full/prepared/segmentation}"
AUTHOR_CHECKPOINT="${SBEA_YOLACT_AUTHOR_CHECKPOINT:-$DATA_ROOT/models/official/fig2/yolact/yolact_plus_resnet50_2941_100000.pth}"
OUTPUT_ROOT="${SBEA_YOLACT_SELECTION_ROOT:-$TRAIN_ROOT/evaluation_checkpoint_selection}"
STATUS="${SBEA_YOLACT_SELECTION_STATUS:-$DATA_ROOT/logs/yolact_checkpoint_selection_20260718.status}"
LOG="${SBEA_YOLACT_SELECTION_LOG:-$DATA_ROOT/logs/yolact_checkpoint_selection_20260718.log}"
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
    if [[ "$monitor_code" == "0" ]]; then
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

cd "$REPO_ROOT"
mkdir -p "$OUTPUT_ROOT" "$MONITOR_ROOT" "$(dirname "$STATUS")" "$(dirname "$LOG")"
rm -f "$STATUS"
printf 'selection_wait_started=%s train_status=%s\n' \
  "$(date --iso-8601=seconds)" "$TRAIN_STATUS" >> "$LOG"

while [[ ! -s "$TRAIN_STATUS" ]]; do
  if [[ ! -s "$TRAIN_PID_FILE" ]]; then
    printf 'missing_training_pid_file=%s\n' "$TRAIN_PID_FILE" >> "$LOG"
    exit 3
  fi
  train_pid="$(tr -d '[:space:]' < "$TRAIN_PID_FILE")"
  if [[ ! "$train_pid" =~ ^[0-9]+$ ]] || ! kill -0 "$train_pid" 2>/dev/null; then
    printf 'training_process_disappeared_without_status pid=%s\n' "$train_pid" >> "$LOG"
    exit 3
  fi
  sleep 30
done

train_code="$(tr -d '[:space:]' < "$TRAIN_STATUS")"
if [[ "$train_code" != "0" ]]; then
  printf 'training_failed_so_selection_refused status=%s\n' "$train_code" >> "$LOG"
  exit 2
fi
printf 'training_success_observed=%s\n' "$(date --iso-8601=seconds)" >> "$LOG"

rm -f "$MONITOR_STOP" "$MONITOR_STATUS"
"$PYTHON" scripts/monitor_resources.py \
  --output-csv "$MONITOR_ROOT/resource_samples.csv" \
  --project-root "$OUTPUT_ROOT" \
  --stop-file "$MONITOR_STOP" \
  --completion-status "$MONITOR_STATUS" \
  --interval-seconds 10 >> "$LOG" 2>&1 &
MONITOR_PID=$!

/usr/bin/time -v "$PYTHON" scripts/select_yolact_checkpoint.py \
  --repo "$REPO_ROOT" \
  --checkpoint-dir "$TRAIN_ROOT" \
  --author-checkpoint "$AUTHOR_CHECKPOINT" \
  --valid-image-root "$DATASET_ROOT/valid/JPEGImages" \
  --valid-annotation "$DATASET_ROOT/coco_annotations/instances_valid.json" \
  --test-image-root "$DATASET_ROOT/test/JPEGImages" \
  --test-annotation "$DATASET_ROOT/coco_annotations/instances_test.json" \
  --output-root "$OUTPUT_ROOT" \
  --device cuda:0 \
  --threshold 0.01 \
  --batch-size 8 \
  --montage-count 12 \
  --required-fraction 1.0 \
  --run-test >> "$LOG" 2>&1
selection_code=$?
printf 'selection_finished=%s status=%s\n' \
  "$(date --iso-8601=seconds)" "$selection_code" >> "$LOG"
exit "$selection_code"
