#!/usr/bin/env bash
set -e
set -o pipefail

ROOT="/home/wk_workspace/code/SBeA"
STORE="/mnt/nas/rat_analyze/SBeA"
OUT="${STORE}/outputs/official_minimal/fig4_behavior/python_l1"
LOG="${STORE}/logs/run_official_behavior_l1_speed_distance.log"
STATUS="${STORE}/logs/run_official_behavior_l1_speed_distance.status"
PID_FILE="${STORE}/logs/run_official_behavior_l1_speed_distance.pid"
SOURCE="${STORE}/data/official_minimal/fig4_behavior/social_struct/M1_M2_rec18-M1M2-20221108_social_struct.mat"

mkdir -p "${OUT}" "${STORE}/logs"
printf '%s\n' "$$" >"${PID_FILE}"
trap 'exit_code=$?; printf "%s\n" "${exit_code}" >"${STATUS}"' EXIT
source /home/miniconda3/etc/profile.d/conda.sh
conda activate sbea
cd "${ROOT}"

{
  python scripts/validate_official_behavior_l1.py \
    --social-struct "${SOURCE}" \
    --output-dir "${OUT}" \
    --modality speed \
    --random-seed 1234 \
    --kmeans-repetitions 50
  python scripts/validate_official_behavior_l1.py \
    --social-struct "${SOURCE}" \
    --output-dir "${OUT}" \
    --modality distance \
    --random-seed 1234 \
    --kmeans-repetitions 50
} >"${LOG}" 2>&1
