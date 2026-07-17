#!/usr/bin/env bash
set -e
set -o pipefail

ROOT="/home/wk_workspace/code/SBeA"
STORE="/mnt/nas/rat_analyze/SBeA"
OUT="${STORE}/outputs/official_minimal/rec11/dlc_multiview_frame0"
LOG="${STORE}/logs/run_dlc_multiview_frame0.log"
STATUS="${STORE}/logs/run_dlc_multiview_frame0.status"
rm -f "${STATUS}"
trap 'exit_code=$?; printf "%s\n" "${exit_code}" >"${STATUS}"' EXIT
source /home/miniconda3/etc/profile.d/conda.sh
conda activate sbea
cd "${ROOT}"

{
  for camera in 0 1 2 3; do
    mkdir -p "${OUT}/camera-${camera}"
    for instance in 0 1; do
      python scripts/run_official_dlc_crop.py \
        --checkpoint-prefix "${STORE}/models/official/fig2/dlc/snapshot-1030000" \
        --video "${STORE}/data/official_minimal/fig2_pose_tracking_rec11/rec11-A1A2-20220803-camera-${camera}.avi" \
        --segmentation-json "${STORE}/data/official_minimal/fig2_pose_tracking_rec11/rec11-A1A2-20220803-camera-${camera}-correctedresult.json" \
        --output-dir "${OUT}/camera-${camera}" \
        --frame 0 \
        --instance "${instance}" \
        --crop-size 320
    done
  done
} >"${LOG}" 2>&1
