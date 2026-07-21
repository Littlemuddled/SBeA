#!/usr/bin/env bash
set -uo pipefail

# 四组消融需要TensorFlow占用GPU，因此排在YOLACT训练及checkpoint评价之后。它与YOLACT
# 选优结论相互独立：上游valid门禁返回2时仍执行消融，但会在日志中保留该状态。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
SELECTION_STATUS="${SBEA_YOLACT_SELECTION_STATUS:-$DATA_ROOT/logs/yolact_checkpoint_selection_20260718.status}"
SELECTION_PID_FILE="${SBEA_YOLACT_SELECTION_PID_FILE:-$DATA_ROOT/logs/yolact_checkpoint_selection_20260718.pid}"
OUTPUT_ROOT="${SBEA_ABLATION_OUTPUT_ROOT:-$DATA_ROOT/outputs/ablations/rec11_vistr_dlc_2x2_20260718}"
STATUS="${SBEA_ABLATION_STATUS:-$DATA_ROOT/logs/rec11_vistr_dlc_2x2_20260718.status}"
LOG="${SBEA_ABLATION_LOG:-$DATA_ROOT/logs/rec11_vistr_dlc_2x2_20260718.log}"
MONITOR_ROOT="$OUTPUT_ROOT/monitoring"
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
mkdir -p "$OUTPUT_ROOT" "$MONITOR_ROOT" "$(dirname "$STATUS")" "$(dirname "$LOG")"
rm -f "$STATUS"
printf 'ablation_wait_started=%s selection_status=%s\n' \
  "$(date --iso-8601=seconds)" "$SELECTION_STATUS" >> "$LOG"
while [[ ! -s "$SELECTION_STATUS" ]]; do
  if [[ ! -s "$SELECTION_PID_FILE" ]]; then
    printf 'missing_selection_pid_file=%s\n' "$SELECTION_PID_FILE" >> "$LOG"
    exit 3
  fi
  selection_pid="$(tr -d '[:space:]' < "$SELECTION_PID_FILE")"
  if [[ ! "$selection_pid" =~ ^[0-9]+$ ]] || ! kill -0 "$selection_pid" 2>/dev/null; then
    printf 'selection_process_disappeared_without_status pid=%s\n' \
      "$selection_pid" >> "$LOG"
    exit 3
  fi
  sleep 30
done
selection_code="$(tr -d '[:space:]' < "$SELECTION_STATUS")"
printf 'selection_finished_observed=%s status=%s ablation_independent_continues=true\n' \
  "$(date --iso-8601=seconds)" "$selection_code" >> "$LOG"

rm -f "$MONITOR_STOP" "$MONITOR_ROOT/resource_monitor.status"
"$PYTHON" scripts/monitor_resources.py \
  --output-csv "$MONITOR_ROOT/resource_samples.csv" \
  --project-root "$OUTPUT_ROOT" \
  --stop-file "$MONITOR_STOP" \
  --completion-status "$MONITOR_ROOT/resource_monitor.status" \
  --interval-seconds 10 >> "$LOG" 2>&1 &
MONITOR_PID=$!

/usr/bin/time -v "$PYTHON" scripts/run_rec11_four_way_ablation.py \
  --repo "$REPO_ROOT" \
  --author-segmentation-root "$DATA_ROOT/data/official_minimal/fig2_pose_tracking_rec11" \
  --current-segmentation-root "$DATA_ROOT/outputs/official_full_from_initial_e2e_20260718/stages/segmentation" \
  --author-pose-root "$DATA_ROOT/outputs/official_minimal/rec11/dlc_video_30s" \
  --current-pose-root "$DATA_ROOT/outputs/official_full_from_initial_e2e_20260718/stages/pose2d" \
  --author-dlc-checkpoint "$DATA_ROOT/models/official/fig2/dlc/snapshot-1030000" \
  --current-dlc-checkpoint "$DATA_ROOT/data/official_full/prepared/dlc/sbea_public_pose-sbea_public-2026-07-18/dlc-models/iteration-0/sbea_public_poseJul18-trainset80shuffle1/train/snapshot-50000" \
  --video-pattern "$DATA_ROOT/data/official_minimal/fig2_pose_tracking_rec11/rec11-A1A2-20220803-camera-{camera}.avi" \
  --calibration "$DATA_ROOT/data/official_minimal/fig2_pose_tracking_rec11/rec11-A1A2-20220803-caliParas.mat" \
  --corrected-identity-csv "$DATA_ROOT/data/official_minimal/fig2_pose_tracking_rec11/rec11-A1A2-20220803-corrpredid.csv" \
  --reference-id3d "$DATA_ROOT/outputs/official_minimal/rec11/reconstruction_30s/rec11-A1A2-20220803-id3d.mat" \
  --output-root "$OUTPUT_ROOT" \
  --device cuda:0 \
  --frame-count 900 \
  --pose-video-frames 900 \
  --max-mean-reprojection 100 >> "$LOG" 2>&1
ablation_code=$?
printf 'ablation_finished=%s status=%s\n' \
  "$(date --iso-8601=seconds)" "$ablation_code" >> "$LOG"
exit "$ablation_code"
