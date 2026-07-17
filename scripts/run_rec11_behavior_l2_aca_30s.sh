#!/usr/bin/env bash
set -e
set -o pipefail

ROOT="/home/wk_workspace/code/SBeA"
STORE="/mnt/nas/rat_analyze/SBeA"
BASE="${STORE}/outputs/official_minimal/rec11/reid_linux_official_masks_30s"
OUT="${BASE}/behavior_l2_aca"
LOG="${STORE}/logs/run_rec11_behavior_l2_aca_30s.log"
STATUS="${STORE}/logs/run_rec11_behavior_l2_aca_30s.status"
PID_FILE="${STORE}/logs/run_rec11_behavior_l2_aca_30s.pid"

mkdir -p "${OUT}" "${STORE}/logs"
printf '%s\n' "$$" >"${PID_FILE}"
trap 'exit_code=$?; printf "%s\n" "${exit_code}" >"${STATUS}"' EXIT
source /home/miniconda3/etc/profile.d/conda.sh
conda activate sbea
cd "${ROOT}"

python scripts/refine_behavior_l2_aca.py \
  --l1-dir "${BASE}/behavior_l1" \
  --initial-dir "${BASE}/behavior_l2_initial_fallback" \
  --output-dir "${OUT}" \
  >"${LOG}" 2>&1
