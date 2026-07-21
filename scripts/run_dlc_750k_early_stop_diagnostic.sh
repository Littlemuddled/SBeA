#!/usr/bin/env bash
set -uo pipefail

REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
PROJECT="$DATA_ROOT/data/official_full/prepared/dlc_camera_holdout_rebuilt_20260720"
CONFIG="$PROJECT/config.yaml"
DIAGNOSTIC_CONFIG="$PROJECT/config_early_snapshot_diagnostic.yaml"
TRAIN_ROOT="$PROJECT/dlc-models/iteration-0/sbea_public_pose_rebuilt_camera_holdoutJul20-trainset90shuffle1/train"
TARGET_SNAPSHOT="$TRAIN_ROOT/snapshot-750000.index"
DLC_PID_FILE="$DATA_ROOT/logs/dlc_camera_holdout_cuda_repair_after_reid_20260719.pid"
DLC_STATUS="$DATA_ROOT/logs/dlc_camera_holdout_cuda_repair_after_reid_20260719.status"
REID_STATUS="$DATA_ROOT/logs/reid_feature_repair_finalize_20260720.status"
REID_PID_FILE="$DATA_ROOT/logs/reid_feature_repair_finalize_20260720.pid"
OUTPUT="$DATA_ROOT/outputs/diagnostics/dlc_750k_early_stop_20260720"
LOG="$DATA_ROOT/logs/dlc_750k_early_stop_20260720.log"
STATUS="$DATA_ROOT/logs/dlc_750k_early_stop_20260720.status"
PID_FILE="$DATA_ROOT/logs/dlc_750k_early_stop_20260720.pid"

# 与正式DLC训练保持同一CUDA运行库解析方式。TensorFlow 2.10本身位于Conda环境，
# cuDNN/CUDA 11动态库同时分布在环境lib和PyTorch wheel目录；缺少这段时评价器会
# 错误报告available devices=[]，不能退回CPU或把该错误当成诊断结果。
ENV_PREFIX="$(dirname "$(dirname "$PYTHON")")"
PYTHON_ABI="$("$PYTHON" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
export LD_LIBRARY_PATH="$ENV_PREFIX/lib:$ENV_PREFIX/lib/python$PYTHON_ABI/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TF_FORCE_GPU_ALLOW_GROWTH=true

finish() {
  local code=$?
  printf '%s\n' "$code" > "$STATUS.tmp"
  mv "$STATUS.tmp" "$STATUS"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

cd "$REPO_ROOT"
mkdir -p "$OUTPUT" "$(dirname "$LOG")"
rm -f "$STATUS"
printf '%s\n' "$$" > "$PID_FILE"
printf 'dlc_early_stop_wait_started=%s target=%s\n' \
  "$(date --iso-8601=seconds)" "$TARGET_SNAPSHOT" >> "$LOG"

# 先让ReID最终评价结束，避免两个临时评价任务同时抢占DLC训练之外的空余GPU。
while [[ ! -s "$REID_STATUS" ]]; do
  if [[ ! -s "$REID_PID_FILE" ]]; then
    printf 'missing_reid_finalize_pid=%s\n' "$REID_PID_FILE" >> "$LOG"
    exit 3
  fi
  reid_pid="$(tr -d '[:space:]' < "$REID_PID_FILE")"
  if [[ ! "$reid_pid" =~ ^[0-9]+$ ]] || ! kill -0 "$reid_pid" 2>/dev/null; then
    printf 'reid_finalize_disappeared_without_status=%s\n' "$reid_pid" >> "$LOG"
    exit 3
  fi
  sleep 30
done
printf 'reid_finalize_observed=%s status=%s\n' \
  "$(date --iso-8601=seconds)" "$(tr -d '[:space:]' < "$REID_STATUS")" >> "$LOG"

while [[ ! -s "$TARGET_SNAPSHOT" ]]; do
  if [[ -s "$DLC_STATUS" ]]; then
    printf 'dlc_finished_before_750k status=%s\n' \
      "$(tr -d '[:space:]' < "$DLC_STATUS")" >> "$LOG"
    exit 3
  fi
  if [[ ! -s "$DLC_PID_FILE" ]]; then
    printf 'missing_dlc_pid=%s\n' "$DLC_PID_FILE" >> "$LOG"
    exit 3
  fi
  dlc_pid="$(tr -d '[:space:]' < "$DLC_PID_FILE")"
  if [[ ! "$dlc_pid" =~ ^[0-9]+$ ]] || ! kill -0 "$dlc_pid" 2>/dev/null; then
    printf 'dlc_disappeared_without_status=%s\n' "$dlc_pid" >> "$LOG"
    exit 3
  fi
  sleep 30
done
sleep 10

"$PYTHON" scripts/set_dlc_snapshot_index.py --config "$CONFIG" \
  --output-config "$DIAGNOSTIC_CONFIG" --snapshot-index all >> "$LOG" 2>&1 || exit $?
"$PYTHON" scripts/evaluate_dlc_project.py \
  --config "$DIAGNOSTIC_CONFIG" --output-root "$OUTPUT/evaluation" \
  --shuffle 1 --training-set-index 0 --gpu 0 \
  >> "$OUTPUT/evaluation.log" 2>&1 || exit $?
"$PYTHON" scripts/analyze_dlc_early_stopping.py \
  --evaluation-summary "$OUTPUT/evaluation/evaluation_summary.json" \
  --output-root "$OUTPUT/decision" --metric 'Test error(px)' \
  --tail-snapshot-count 3 --material-improvement-px 0.1 \
  --required-post-lr-iteration 750000 >> "$LOG" 2>&1 || exit $?
printf 'dlc_early_stop_diagnostic_finished=%s\n' \
  "$(date --iso-8601=seconds)" >> "$LOG"
