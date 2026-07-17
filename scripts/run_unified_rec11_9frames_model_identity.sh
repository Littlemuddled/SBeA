#!/usr/bin/env bash
set -e
set -o pipefail

ROOT="/home/wk_workspace/code/SBeA"
STORE="/mnt/nas/rat_analyze/SBeA"
CONFIG="${ROOT}/configs/official_rec11_9frames_model_identity.yaml"
LOG="${STORE}/logs/run_unified_rec11_9frames_model_identity.log"
STATUS="${STORE}/logs/run_unified_rec11_9frames_model_identity.status"
PID_FILE="${STORE}/logs/run_unified_rec11_9frames_model_identity.pid"

mkdir -p "${STORE}/logs"
printf '%s\n' "$$" >"${PID_FILE}"
trap 'exit_code=$?; printf "%s\n" "${exit_code}" >"${STATUS}"' EXIT
source /home/miniconda3/etc/profile.d/conda.sh
conda activate sbea
cd "${ROOT}"

python scripts/run_pipeline.py \
  --config "${CONFIG}" \
  --device cuda:0 \
  >"${LOG}" 2>&1
