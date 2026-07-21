#!/usr/bin/env bash
set -uo pipefail

# 恢复忠实VisTR的严格选模。训练与既有valid结果保持不变，仅补跑不可读权重导致的失败项。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
DATASET="$DATA_ROOT/data/official_full/extracted/SM_fig1_data/SBM-VIS-VIStR-12"
AUTHOR_CHECKPOINT="$DATA_ROOT/data/official_full/extracted/fig2_data/well-trained models/vistr/checkpoint0014.pth"
EXPERIMENT_ROOT="$DATA_ROOT/outputs/experiments/vistr_faithful_coco_r101_30e_20260719"
TRAIN_ROOT="$EXPERIMENT_ROOT/training"
SELECTION_ROOT="$EXPERIMENT_ROOT/checkpoint_selection"
MONITOR_ROOT="$SELECTION_ROOT/recovery_monitoring"
LOG="$DATA_ROOT/logs/vistr_selection_recovery_20260720.log"
STATUS="$DATA_ROOT/logs/vistr_selection_recovery_20260720.status"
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
mkdir -p "$SELECTION_ROOT" "$MONITOR_ROOT" "$(dirname "$STATUS")"
rm -f "$STATUS" "$MONITOR_STOP" "$MONITOR_ROOT/resource_monitor.status"

if [[ ! -r "$AUTHOR_CHECKPOINT" ]]; then
  printf 'unreadable_author_checkpoint=%s\n' "$AUTHOR_CHECKPOINT" >> "$LOG"
  exit 3
fi
author_digest="$(sha256sum "$AUTHOR_CHECKPOINT" | awk '{print $1}')"
if [[ "$author_digest" != "7eb2ef175f2093dd0c4268c998e7cebcd77df57d2cce0e32f141578f430325c7" ]]; then
  printf 'author_checkpoint_sha256_mismatch=%s\n' "$author_digest" >> "$LOG"
  exit 3
fi

checkpoint_count="$(find "$TRAIN_ROOT" -maxdepth 1 -type f -name 'checkpoint_epoch_*.pth' | wc -l)"
readable_checkpoint_count="$(find "$TRAIN_ROOT" -maxdepth 1 -type f -name 'checkpoint_epoch_*.pth' -readable | wc -l)"
if [[ "$checkpoint_count" != "30" ]]; then
  printf 'checkpoint_count=%s expected=30\n' "$checkpoint_count" >> "$LOG"
  exit 3
fi
printf 'checkpoint_count=%s readable_checkpoint_count=%s\n' \
  "$checkpoint_count" "$readable_checkpoint_count" >> "$LOG"

printf 'vistr_selection_recovery_started=%s author_sha256=%s\n' \
  "$(date --iso-8601=seconds)" "$author_digest" >> "$LOG"
"$PYTHON" scripts/monitor_resources.py \
  --output-csv "$MONITOR_ROOT/resource_samples.csv" \
  --project-root "$SELECTION_ROOT" --stop-file "$MONITOR_STOP" \
  --completion-status "$MONITOR_ROOT/resource_monitor.status" \
  --interval-seconds 2 >> "$LOG" 2>&1 &
MONITOR_PID=$!

"$PYTHON" scripts/select_vistr_checkpoint.py \
  --repo "$REPO_ROOT" --checkpoint-dir "$TRAIN_ROOT" \
  --author-checkpoint "$AUTHOR_CHECKPOINT" --dataset-root "$DATASET" \
  --output-root "$SELECTION_ROOT" --device cuda:0 \
  --minimum-reference-fraction 1.0 \
  --maximum-area-median-relative-deviation 0.2 --run-test >> "$LOG" 2>&1
selection_code=$?
printf 'vistr_selection_recovery_finished=%s status=%s\n' \
  "$(date --iso-8601=seconds)" "$selection_code" >> "$LOG"
exit "$selection_code"
