#!/usr/bin/env bash
set -e
set -o pipefail

ROOT="/home/wk_workspace/code/SBeA"
STORE="/mnt/nas/rat_analyze/SBeA"
LOG="${STORE}/logs/run_reid_video_validation.log"
STATUS="${STORE}/logs/run_reid_video_validation.status"
rm -f "${STATUS}"
trap 'exit_code=$?; printf "%s\n" "${exit_code}" >"${STATUS}"' EXIT
source /home/miniconda3/etc/profile.d/conda.sh
conda activate sbea
cd "${ROOT}"

{
  for animal in A1 A2; do
    rec=1
    [[ "${animal}" == "A2" ]] && rec=2
    python scripts/evaluate_reid_video_samples.py \
      --checkpoint "${STORE}/models/official/fig3/id_50cm/reidmodel-body-test20220803-multi-True-effnet.pt" \
      --video "${STORE}/data/official_minimal/fig3_id50_validation/rec${rec}-${animal}-20220803-camera-1.avi" \
      --segmentation-json "${STORE}/data/official_minimal/fig3_id50_validation/rec${rec}-${animal}-20220803-camera-1-correctedresult.json" \
      --output "${STORE}/outputs/official_minimal/fig3_id50_validation/${animal}/reid_video_samples.json" \
      --samples 30 \
      --batch-size 32
  done
} >"${LOG}" 2>&1
