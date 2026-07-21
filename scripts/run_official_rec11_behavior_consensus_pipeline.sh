#!/usr/bin/env bash
# 900帧公开rec11行为主链到五seed共识的统一runner实测。
set -uo pipefail

REPO_ROOT="/home/wk_workspace/code/SBeA"
PYTHON="/home/miniconda3/envs/sbea/bin/python"
DATA_ROOT="/mnt/nas/rat_analyze/SBeA"
CONFIG="$REPO_ROOT/configs/official_rec11_30s_behavior_consensus.yaml"
LOG="$DATA_ROOT/logs/run_official_rec11_behavior_consensus_pipeline_20260719.log"
STATUS="$DATA_ROOT/logs/run_official_rec11_behavior_consensus_pipeline_20260719.status"

cd "$REPO_ROOT" || exit 3
printf 'unified_behavior_consensus_started=%s config=%s\n' \
  "$(date --iso-8601=seconds)" "$CONFIG" >> "$LOG"
/usr/bin/time -v "$PYTHON" scripts/run_pipeline.py \
  --config "$CONFIG" --device cuda:0 >> "$LOG" 2>&1
code=$?
printf '%s\n' "$code" > "$STATUS"
printf 'unified_behavior_consensus_finished=%s status=%s\n' \
  "$(date --iso-8601=seconds)" "$code" >> "$LOG"
exit "$code"
