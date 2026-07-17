#!/usr/bin/env bash
set -e
set -o pipefail

ROOT="/home/wk_workspace/code/SBeA"
STORE="/mnt/nas/rat_analyze/SBeA"
OUT="${STORE}/outputs/official_minimal/fig4_behavior/python_full"
LOG="${STORE}/logs/run_official_dtak_full.log"
STATUS="${STORE}/logs/run_official_dtak_full.status"

rm -f "${STATUS}"
trap 'exit_code=$?; printf "%s\n" "${exit_code}" >"${STATUS}"' EXIT
source /home/miniconda3/etc/profile.d/conda.sh
conda activate sbea
export NUMBA_NUM_THREADS="${NUMBA_NUM_THREADS:-8}"
cd "${ROOT}"
python scripts/recompute_official_dtak_full.py \
  --repo "${ROOT}" \
  --data-sample-cell "${STORE}/data/official_minimal/fig4_behavior/SBeA_data_sample_cell_20221130.mat" \
  --official-dist-mat "${STORE}/data/official_minimal/fig4_behavior/SBeA_dist_mat_all_20221130.mat" \
  --output-dir "${OUT}" \
  --sigma 1 \
  >"${LOG}" 2>&1
