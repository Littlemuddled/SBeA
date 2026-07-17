#!/usr/bin/env bash
set -e
set -o pipefail

ROOT="/home/wk_workspace/code/SBeA"
STORE="/mnt/nas/rat_analyze/SBeA"
DATA="${STORE}/data/official_minimal/fig2_pose_tracking_rec11"
OUT="${STORE}/outputs/official_minimal/rec11/reid_linux_official_masks_30s"
LOG="${STORE}/logs/run_reid_rec11_official_masks_30s.log"
STATUS="${STORE}/logs/run_reid_rec11_official_masks_30s.status"
PID_FILE="${STORE}/logs/run_reid_rec11_official_masks_30s.pid"
REC="${STORE}/outputs/official_minimal/rec11/reconstruction_30s/rec11-A1A2-20220803-reconstruction.npz"
CHECKPOINT="${STORE}/models/official/fig3/id_50cm/reidmodel-body-test20220803-multi-True-effnet.pt"

mkdir -p "${OUT}" "${STORE}/logs"
printf '%s\n' "$$" >"${PID_FILE}"
trap 'exit_code=$?; printf "%s\n" "${exit_code}" >"${STATUS}"' EXIT
source /home/miniconda3/etc/profile.d/conda.sh
conda activate sbea
cd "${ROOT}"

python scripts/predict_reid_tracks.py \
  --videos \
    "${DATA}/rec11-A1A2-20220803-camera-0.avi" \
    "${DATA}/rec11-A1A2-20220803-camera-1.avi" \
    "${DATA}/rec11-A1A2-20220803-camera-2.avi" \
    "${DATA}/rec11-A1A2-20220803-camera-3.avi" \
  --segmentations \
    "${DATA}/rec11-A1A2-20220803-camera-0-correctedresult.json" \
    "${DATA}/rec11-A1A2-20220803-camera-1-correctedresult.json" \
    "${DATA}/rec11-A1A2-20220803-camera-2-correctedresult.json" \
    "${DATA}/rec11-A1A2-20220803-camera-3-correctedresult.json" \
  --reconstruction-npz "${REC}" \
  --checkpoint "${CHECKPOINT}" \
  --animal-ids A1,A2 \
  --output-dir "${OUT}" \
  --output-stem rec11-A1A2-20220803-model \
  --device cuda:0 \
  --batch-size 32 \
  --reference-csv "${DATA}/rec11-A1A2-20220803-corrpredid.csv" \
  --official-id3d "${DATA}/rec11-A1A2-20220803-id3d.mat" \
  >"${LOG}" 2>&1
