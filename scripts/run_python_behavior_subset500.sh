#!/usr/bin/env bash
set -e
set -o pipefail

ROOT="/home/wk_workspace/code/SBeA"
STORE="/mnt/nas/rat_analyze/SBeA"
OUT="${STORE}/outputs/official_minimal/fig4_behavior/python_subset500"
LOG="${STORE}/logs/run_python_behavior_subset500.log"
STATUS="${STORE}/logs/run_python_behavior_subset500.status"

rm -f "${STATUS}"
trap 'exit_code=$?; printf "%s\n" "${exit_code}" >"${STATUS}"' EXIT
source /home/miniconda3/etc/profile.d/conda.sh
conda activate sbea
cd "${ROOT}"
python scripts/run_python_behavior_subset.py \
  --repo "${ROOT}" \
  --data-sample-cell "${STORE}/data/official_minimal/fig4_behavior/SBeA_data_sample_cell_20221130.mat" \
  --output-dir "${OUT}" \
  --module-count 500 \
  --sigma 1 \
  --random-state 42 \
  >"${LOG}" 2>&1
