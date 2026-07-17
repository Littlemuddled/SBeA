#!/usr/bin/env bash
set -e
set -o pipefail

ROOT="/home/wk_workspace/code/SBeA"
STORE="/mnt/nas/rat_analyze/SBeA"
OUT="${STORE}/outputs/official_minimal/fig4_behavior/python_full"
LOG="${STORE}/logs/run_python_behavior_full.log"
STATUS="${STORE}/logs/run_python_behavior_full.status"
DTAK_STATUS="${STORE}/logs/run_official_dtak_full.status"

rm -f "${STATUS}"
trap 'exit_code=$?; printf "%s\n" "${exit_code}" >"${STATUS}"' EXIT
if [[ ! -f "${DTAK_STATUS}" ]] || [[ "$(tr -d '[:space:]' <"${DTAK_STATUS}")" != "0" ]]; then
  echo "Full DTAK task has not succeeded: ${DTAK_STATUS}" >"${LOG}"
  exit 1
fi
source /home/miniconda3/etc/profile.d/conda.sh
conda activate sbea
export NUMBA_NUM_THREADS="${NUMBA_NUM_THREADS:-8}"
cd "${ROOT}"
python scripts/run_python_behavior_subset.py \
  --repo "${ROOT}" \
  --data-sample-cell "${STORE}/data/official_minimal/fig4_behavior/SBeA_data_sample_cell_20221130.mat" \
  --similarity-path "${OUT}/dtak_similarity_full.npy" \
  --output-dir "${OUT}" \
  --module-count 0 \
  --sigma 1 \
  --random-state 42 \
  --umap-min-dist 0.051 \
  >"${LOG}" 2>&1
