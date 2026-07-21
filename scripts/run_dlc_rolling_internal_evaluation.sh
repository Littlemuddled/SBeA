#!/usr/bin/env bash
set -uo pipefail

# 修正学习率后的DLC长训采用作者batch=1，训练单独运行无法持续吃满4090D。
# 本任务只在完整checkpoint落盘后评价冻结权重，复用DLC官方评价缓存；既不改变梯度，
# 又把空余GPU用于最终必须执行的内部选模证据。1030k留给主wrapper避免终点并发写结果。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
PROJECT="$DATA_ROOT/data/official_full/prepared/dlc_camera_holdout_rebuilt_20260720"
CONFIG="$PROJECT/config_early_snapshot_diagnostic.yaml"
TRAIN_ROOT="$PROJECT/dlc-models/iteration-0/sbea_public_pose_rebuilt_camera_holdoutJul20-trainset90shuffle1/train"
DLC_PID_FILE="$DATA_ROOT/logs/dlc_camera_holdout_cuda_repair_after_reid_20260719.pid"
DLC_STATUS="$DATA_ROOT/logs/dlc_camera_holdout_cuda_repair_after_reid_20260719.status"
OUTPUT_ROOT="$DATA_ROOT/outputs/diagnostics/dlc_rolling_internal_20260720"
LOG="$DATA_ROOT/logs/dlc_rolling_internal_20260720.log"
STATUS="$DATA_ROOT/logs/dlc_rolling_internal_20260720.status"
PID_FILE="$DATA_ROOT/logs/dlc_rolling_internal_20260720.pid"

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
mkdir -p "$OUTPUT_ROOT" "$(dirname "$STATUS")"
rm -f "$STATUS"
printf '%s\n' "$$" > "$PID_FILE.tmp"
mv "$PID_FILE.tmp" "$PID_FILE"

for target in 800000 850000 900000 950000 1000000; do
  prefix="$TRAIN_ROOT/snapshot-$target"
  while [[ ! -s "$prefix.index" || ! -s "$prefix.meta" \
           || ! -s "$prefix.data-00000-of-00001" ]]; do
    if [[ -s "$DLC_STATUS" ]]; then
      printf 'dlc_finished_before_rolling_target=%s status=%s\n' \
        "$target" "$(tr -d '[:space:]' < "$DLC_STATUS")" >> "$LOG"
      exit 3
    fi
    if [[ ! -s "$DLC_PID_FILE" ]]; then
      printf 'missing_dlc_pid_for_rolling_target=%s\n' "$target" >> "$LOG"
      exit 3
    fi
    dlc_pid="$(tr -d '[:space:]' < "$DLC_PID_FILE")"
    if [[ ! "$dlc_pid" =~ ^[0-9]+$ ]] || ! kill -0 "$dlc_pid" 2>/dev/null; then
      printf 'dlc_disappeared_before_rolling_target=%s pid=%s\n' \
        "$target" "$dlc_pid" >> "$LOG"
      exit 3
    fi
    sleep 30
  done
  sleep 10
  output="$OUTPUT_ROOT/iteration-$target"
  mkdir -p "$output"
  printf 'rolling_dlc_evaluation_started=%s target=%s\n' \
    "$(date --iso-8601=seconds)" "$target" >> "$LOG"
  /usr/bin/time -v "$PYTHON" scripts/evaluate_dlc_project.py \
    --config "$CONFIG" --output-root "$output" \
    --shuffle 1 --training-set-index 0 --gpu 0 >> "$LOG" 2>&1 || exit $?
  if [[ ! -s "$output/evaluation_summary.json" \
        || ! -s "$output/dlc_pose_pixel_error.png" \
        || ! -s "$output/dlc_labeled_samples.jpg" ]]; then
    printf 'rolling_dlc_outputs_incomplete_target=%s\n' "$target" >> "$LOG"
    exit 3
  fi
  printf 'rolling_dlc_evaluation_finished=%s target=%s\n' \
    "$(date --iso-8601=seconds)" "$target" >> "$LOG"
done

