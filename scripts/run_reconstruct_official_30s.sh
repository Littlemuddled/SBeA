#!/usr/bin/env bash
set -e
set -o pipefail

ROOT="/home/wk_workspace/code/SBeA"
STORE="/mnt/nas/rat_analyze/SBeA"
DATA="${STORE}/data/official_minimal/fig2_pose_tracking_rec11"
POSES="${STORE}/outputs/official_minimal/rec11/dlc_video_30s"
OUT="${STORE}/outputs/official_minimal/rec11/reconstruction_30s"
DLC_STATUS="${STORE}/logs/run_dlc_official_30s.status"
LOG="${STORE}/logs/run_reconstruct_official_30s.log"
STATUS="${STORE}/logs/run_reconstruct_official_30s.status"

rm -f "${STATUS}"
trap 'exit_code=$?; printf "%s\n" "${exit_code}" >"${STATUS}"' EXIT
while [[ ! -f "${DLC_STATUS}" ]]; do
  sleep 30
done
if [[ "$(tr -d '[:space:]' <"${DLC_STATUS}")" != "0" ]]; then
  echo "DLC task did not succeed; status=$(cat "${DLC_STATUS}")" >"${LOG}"
  exit 1
fi

source /home/miniconda3/etc/profile.d/conda.sh
conda activate sbea
cd "${ROOT}"
mkdir -p "${OUT}"
{
  date --iso-8601=seconds
  python scripts/reconstruct_official_30s.py \
    --pose-root "${POSES}" \
    --calibration "${DATA}/rec11-A1A2-20220803-caliParas.mat" \
    --corrected-identity-csv "${DATA}/rec11-A1A2-20220803-corrpredid.csv" \
    --official-id3d "${DATA}/rec11-A1A2-20220803-id3d.mat" \
    --output-dir "${OUT}" \
    --score-threshold 0.5 \
    --max-mean-reprojection 100
  date --iso-8601=seconds
} >"${LOG}" 2>&1
