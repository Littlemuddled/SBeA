#!/usr/bin/env bash
set -eo pipefail

repo=/home/wk_workspace/code/SBeA
store=/mnt/nas/rat_analyze/SBeA
data="$store/data/official_minimal/fig2_pose_tracking_rec11"
output="$store/outputs/official_minimal/rec11/reid_linux_official_masks_30s_temporal_viterbi"

source /home/miniconda3/etc/profile.d/conda.sh
conda activate sbea
cd "$repo"

python scripts/predict_reid_tracks.py \
  --videos \
    "$data/rec11-A1A2-20220803-camera-0.avi" \
    "$data/rec11-A1A2-20220803-camera-1.avi" \
    "$data/rec11-A1A2-20220803-camera-2.avi" \
    "$data/rec11-A1A2-20220803-camera-3.avi" \
  --segmentations \
    "$data/rec11-A1A2-20220803-camera-0-correctedresult.json" \
    "$data/rec11-A1A2-20220803-camera-1-correctedresult.json" \
    "$data/rec11-A1A2-20220803-camera-2-correctedresult.json" \
    "$data/rec11-A1A2-20220803-camera-3-correctedresult.json" \
  --reconstruction-npz \
    "$store/outputs/official_minimal/rec11/reconstruction_30s/rec11-A1A2-20220803-reconstruction.npz" \
  --checkpoint \
    "$store/models/official/fig3/id_50cm/reidmodel-body-test20220803-multi-True-effnet.pt" \
  --animal-ids A1,A2 \
  --class-names A1,A10,A2,A3,A4,A5,A6,A7,A8,A9 \
  --identity-correction temporal_viterbi \
  --temporal-motion-scale 50 \
  --temporal-motion-weight 0.5 \
  --temporal-switch-penalty 1 \
  --temporal-max-states 120 \
  --coordinate-track-order 1,0 \
  --reference-csv "$data/rec11-A1A2-20220803-corrpredid.csv" \
  --official-id3d "$data/rec11-A1A2-20220803-id3d.mat" \
  --output-dir "$output" \
  --output-stem rec11-A1A2-20220803-model-temporal \
  --device cuda:0 \
  --batch-size 64 \
  --max-frames 900
