#!/usr/bin/env bash
set -e
set -o pipefail

ROOT="/home/wk_workspace/code/SBeA"
STORE="/mnt/nas/rat_analyze/SBeA"
SOURCE="${STORE}/outputs/official_minimal/rec11/reid_linux_official_masks_30s/social_features/social_features.npz"
OUT="${STORE}/outputs/official_minimal/rec11/reid_linux_official_masks_30s/behavior_l1"
LOG="${STORE}/logs/run_rec11_behavior_l1_30s.log"
STATUS="${STORE}/logs/run_rec11_behavior_l1_30s.status"
PID_FILE="${STORE}/logs/run_rec11_behavior_l1_30s.pid"

mkdir -p "${OUT}" "${STORE}/logs"
printf '%s\n' "$$" >"${PID_FILE}"
trap 'exit_code=$?; printf "%s\n" "${exit_code}" >"${STATUS}"' EXIT
source /home/miniconda3/etc/profile.d/conda.sh
conda activate sbea
cd "${ROOT}"

python scripts/decompose_behavior_l1.py \
  --social-features "${SOURCE}" \
  --output-dir "${OUT}" \
  --batch-length 9000 \
  --random-seed 1234 \
  >"${LOG}" 2>&1
