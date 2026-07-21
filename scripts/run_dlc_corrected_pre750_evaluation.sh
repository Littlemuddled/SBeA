#!/usr/bin/env bash
set -uo pipefail

# 在修复后的600k恢复训练继续运行时，提前评价已经冻结且确认有效的<=600k快照。
# 评价只读checkpoint并写独立输出，利用DLC batch=1训练留下的GPU余量；后续750k诊断
# 仍会调用同一官方evaluate_network，并以完整曲线生成最终早停决定。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
PROJECT="$DATA_ROOT/data/official_full/prepared/dlc_camera_holdout_rebuilt_20260720"
CONFIG="$PROJECT/config_early_snapshot_diagnostic.yaml"
TRAIN_ROOT="$PROJECT/dlc-models/iteration-0/sbea_public_pose_rebuilt_camera_holdoutJul20-trainset90shuffle1/train"
OUTPUT="$DATA_ROOT/outputs/diagnostics/dlc_corrected_pre750_internal_20260720"
LOG="$DATA_ROOT/logs/dlc_corrected_pre750_internal_20260720.log"
STATUS="$DATA_ROOT/logs/dlc_corrected_pre750_internal_20260720.status"
PID_FILE="$DATA_ROOT/logs/dlc_corrected_pre750_internal_20260720.pid"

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
mkdir -p "$OUTPUT" "$(dirname "$STATUS")"
rm -f "$STATUS"
printf '%s\n' "$$" > "$PID_FILE.tmp"
mv "$PID_FILE.tmp" "$PID_FILE"
for required in "$CONFIG" "$TRAIN_ROOT/snapshot-600000.index" \
  "$TRAIN_ROOT/snapshot-600000.meta" \
  "$TRAIN_ROOT/snapshot-600000.data-00000-of-00001"; do
  if [[ ! -s "$required" ]]; then
    printf 'missing_pre750_input=%s\n' "$required" >> "$LOG"
    exit 3
  fi
done
# 允许纳入运行时已完成的650k/700k正确快照，但750k必须交给正式早停任务，
# 避免两个评价wrapper在同一里程碑同时启动。
if [[ -s "$TRAIN_ROOT/snapshot-750000.index" ]]; then
  printf 'pre750_started_after_750k_appeared=true\n' >> "$LOG"
  exit 3
fi

printf 'dlc_corrected_pre750_evaluation_started=%s\n' \
  "$(date --iso-8601=seconds)" >> "$LOG"
/usr/bin/time -v "$PYTHON" scripts/evaluate_dlc_project.py \
  --config "$CONFIG" --output-root "$OUTPUT" \
  --shuffle 1 --training-set-index 0 --gpu 0 >> "$LOG" 2>&1 || exit $?
"$PYTHON" scripts/analyze_dlc_early_stopping.py \
  --evaluation-summary "$OUTPUT/evaluation_summary.json" \
  --output-root "$OUTPUT/pre750_evidence" --metric 'Test error(px)' \
  --tail-snapshot-count 3 --material-improvement-px 0.1 \
  --required-post-lr-iteration 750000 >> "$LOG" 2>&1 || exit $?
printf 'dlc_corrected_pre750_evaluation_finished=%s\n' \
  "$(date --iso-8601=seconds)" >> "$LOG"
