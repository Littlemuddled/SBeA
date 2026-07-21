#!/usr/bin/env bash
set -uo pipefail

# 第一个正式10k断点出现后立即做一次valid探针。它不看test、不改变训练状态；即使未达
# 作者基线也会保留完整评价并返回2，100k训练继续运行。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
TRAIN_ROOT="${SBEA_YOLACT_OUTPUT_ROOT:-$DATA_ROOT/outputs/experiments/yolact_full_100k_20260718}"
TRAIN_PID_FILE="${SBEA_YOLACT_PID_FILE:-$DATA_ROOT/logs/yolact_full_100k_20260718.pid}"
CHECKPOINT="$TRAIN_ROOT/checkpoint_iteration_0010000.pth"
DATASET_ROOT="$DATA_ROOT/data/official_full/prepared/segmentation"
AUTHOR_CHECKPOINT="$DATA_ROOT/models/official/fig2/yolact/yolact_plus_resnet50_2941_100000.pth"
OUTPUT_ROOT="$TRAIN_ROOT/evaluation_checkpoint_selection"
STATUS="$DATA_ROOT/logs/yolact_10k_early_probe_20260718.status"
LOG="$DATA_ROOT/logs/yolact_10k_early_probe_20260718.log"
MONITOR_ROOT="$OUTPUT_ROOT/monitoring_10k_probe"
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
mkdir -p "$OUTPUT_ROOT" "$MONITOR_ROOT" "$(dirname "$STATUS")"
rm -f "$STATUS"
printf 'early_probe_wait_started=%s checkpoint=%s\n' \
  "$(date --iso-8601=seconds)" "$CHECKPOINT" >> "$LOG"
while [[ ! -s "$CHECKPOINT" ]]; do
  if [[ ! -s "$TRAIN_PID_FILE" ]]; then
    printf 'missing_training_pid_file=%s\n' "$TRAIN_PID_FILE" >> "$LOG"
    exit 3
  fi
  train_pid="$(tr -d '[:space:]' < "$TRAIN_PID_FILE")"
  if [[ ! "$train_pid" =~ ^[0-9]+$ ]] || ! kill -0 "$train_pid" 2>/dev/null; then
    printf 'training_process_disappeared_before_10k pid=%s\n' "$train_pid" >> "$LOG"
    exit 3
  fi
  sleep 15
done
printf 'early_probe_checkpoint_ready=%s size=%s\n' \
  "$(date --iso-8601=seconds)" "$(stat -c %s "$CHECKPOINT")" >> "$LOG"

rm -f "$MONITOR_STOP" "$MONITOR_ROOT/resource_monitor.status"
"$PYTHON" scripts/monitor_resources.py \
  --output-csv "$MONITOR_ROOT/resource_samples.csv" \
  --project-root "$OUTPUT_ROOT" \
  --stop-file "$MONITOR_STOP" \
  --completion-status "$MONITOR_ROOT/resource_monitor.status" \
  --interval-seconds 5 >> "$LOG" 2>&1 &
MONITOR_PID=$!

/usr/bin/time -v "$PYTHON" scripts/select_yolact_checkpoint.py \
  --repo "$REPO_ROOT" \
  --checkpoint-dir "$TRAIN_ROOT" \
  --checkpoint-pattern "checkpoint_iteration_0010000.pth" \
  --author-checkpoint "$AUTHOR_CHECKPOINT" \
  --valid-image-root "$DATASET_ROOT/valid/JPEGImages" \
  --valid-annotation "$DATASET_ROOT/coco_annotations/instances_valid.json" \
  --output-root "$OUTPUT_ROOT" \
  --device cuda:0 \
  --threshold 0.01 \
  --batch-size 8 \
  --montage-count 12 \
  --required-fraction 1.0 >> "$LOG" 2>&1
probe_code=$?
printf 'early_probe_finished=%s status=%s test_evaluated=false\n' \
  "$(date --iso-8601=seconds)" "$probe_code" >> "$LOG"
exit "$probe_code"
