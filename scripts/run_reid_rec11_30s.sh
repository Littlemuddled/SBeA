#!/usr/bin/env bash
set -e
set -o pipefail

ROOT="/home/wk_workspace/code/SBeA"
STORE="/mnt/nas/rat_analyze/SBeA"
OUT="${STORE}/outputs/official_minimal/rec11/reid_linux_30s"
LOG="${STORE}/logs/run_reid_rec11_30s.log"
STATUS="${STORE}/logs/run_reid_rec11_30s.status"
PID_FILE="${STORE}/logs/run_reid_rec11_30s.pid"
VID="${STORE}/data/official_minimal/fig2_pose_tracking_rec11"
SEG="${STORE}/outputs/official_minimal/rec11/vistr_video_30s"
REC="${STORE}/outputs/official_minimal/rec11/reconstruction_30s/rec11-A1A2-20220803-reconstruction.npz"
CHECKPOINT="${STORE}/models/official/fig3/id_50cm/reidmodel-body-test20220803-multi-True-effnet.pt"
REFERENCE="${VID}/rec11-A1A2-20220803-corrpredid.csv"

mkdir -p "${OUT}" "${STORE}/logs"
printf '%s\n' "$$" >"${PID_FILE}"
trap 'exit_code=$?; printf "%s\n" "${exit_code}" >"${STATUS}"' EXIT
source /home/miniconda3/etc/profile.d/conda.sh
conda activate sbea
cd "${ROOT}"

python scripts/predict_reid_tracks.py \
  --videos \
    "${VID}/rec11-A1A2-20220803-camera-0.avi" \
    "${VID}/rec11-A1A2-20220803-camera-1.avi" \
    "${VID}/rec11-A1A2-20220803-camera-2.avi" \
    "${VID}/rec11-A1A2-20220803-camera-3.avi" \
  --segmentations \
    "${SEG}/camera-0/rec11-A1A2-20220803-camera-0-correctedresult.json" \
    "${SEG}/camera-1/rec11-A1A2-20220803-camera-1-correctedresult.json" \
    "${SEG}/camera-2/rec11-A1A2-20220803-camera-2-correctedresult.json" \
    "${SEG}/camera-3/rec11-A1A2-20220803-camera-3-correctedresult.json" \
  --reconstruction-npz "${REC}" \
  --checkpoint "${CHECKPOINT}" \
  --animal-ids A1,A2 \
  --output-dir "${OUT}" \
  --device cuda:0 \
  --batch-size 32 \
  --reference-csv "${REFERENCE}" \
  >"${LOG}" 2>&1
