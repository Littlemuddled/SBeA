#!/usr/bin/env bash
set -e
set -o pipefail

ROOT="/home/wk_workspace/code/SBeA"
STORE="/mnt/nas/rat_analyze/SBeA"
DATA="${STORE}/data/official_minimal/fig2_pose_tracking_rec11"
OUT="${STORE}/outputs/official_minimal/rec11/dlc_video_30s"
LOG="${STORE}/logs/run_dlc_official_30s.log"
STATUS="${STORE}/logs/run_dlc_official_30s.status"

rm -f "${STATUS}"
trap 'exit_code=$?; printf "%s\n" "${exit_code}" >"${STATUS}"' EXIT
source /home/miniconda3/etc/profile.d/conda.sh
conda activate sbea
cd "${ROOT}"

mkdir -p "${OUT}"
{
  date --iso-8601=seconds
  for camera in 0 1 2 3; do
    echo "camera=${camera} start=$(date --iso-8601=seconds)"
    python scripts/run_official_dlc_video.py \
      --checkpoint-prefix "${STORE}/models/official/fig2/dlc/snapshot-1030000" \
      --video "${DATA}/rec11-A1A2-20220803-camera-${camera}.avi" \
      --segmentation-json "${DATA}/rec11-A1A2-20220803-camera-${camera}-correctedresult.json" \
      --output-dir "${OUT}/camera-${camera}" \
      --max-frames 900 \
      --batch-size 1
    echo "camera=${camera} end=$(date --iso-8601=seconds)"
  done
  date --iso-8601=seconds
} >"${LOG}" 2>&1
