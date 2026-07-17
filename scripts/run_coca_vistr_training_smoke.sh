#!/usr/bin/env bash
set -eo pipefail

source /home/miniconda3/etc/profile.d/conda.sh
conda activate sbea
cd /home/wk_workspace/code/SBeA

RUN_NAME=${RUN_NAME:-vistr_coca_smoke}
DATASET=${DATASET:-/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/coca_official_masks_9f}
INITIAL=/mnt/nas/rat_analyze/SBeA/models/official/fig2/vistr/checkpoint0014.pth
OUTPUT=${OUTPUT:-/mnt/nas/rat_analyze/SBeA/outputs/training/$RUN_NAME}
LOG=/mnt/nas/rat_analyze/SBeA/logs/train_${RUN_NAME}.log
STATUS=/mnt/nas/rat_analyze/SBeA/logs/train_${RUN_NAME}.status
PID_FILE=/mnt/nas/rat_analyze/SBeA/logs/train_${RUN_NAME}.pid

mkdir -p "$OUTPUT" "$(dirname "$LOG")"
rm -f "$STATUS"
echo $$ > "$PID_FILE"
set +e
python scripts/train_vistr.py \
  --dataset-root "$DATASET" \
  --initial-checkpoint "$INITIAL" \
  --output-dir "$OUTPUT" \
  --device cuda:0 \
  --epochs 1 \
  --batch-size 1 \
  --workers 0 \
  --maximum-samples 1 \
  2>&1 | tee "$LOG"
code=${PIPESTATUS[0]}
set -e
echo "$code" > "$STATUS"
exit "$code"
