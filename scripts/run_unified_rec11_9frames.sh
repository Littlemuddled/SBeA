#!/usr/bin/env bash
set -e
set -o pipefail

ROOT="/home/wk_workspace/code/SBeA"
STORE="/mnt/nas/rat_analyze/SBeA"
LOG="${STORE}/logs/run_unified_rec11_9frames.log"
STATUS="${STORE}/logs/run_unified_rec11_9frames.status"

rm -f "${STATUS}"
trap 'exit_code=$?; printf "%s\n" "${exit_code}" >"${STATUS}"' EXIT
source /home/miniconda3/etc/profile.d/conda.sh
conda activate sbea
cd "${ROOT}"
python scripts/run_pipeline.py \
  --config configs/official_rec11_9frames.yaml \
  --device cuda:0 \
  >"${LOG}" 2>&1
