#!/usr/bin/env bash
set -e
set -o pipefail

repo=/home/wk_workspace/code/SBeA
store=/mnt/nas/rat_analyze/SBeA
data="$store/data/official_minimal/fig2_pose_tracking_rec11"
variant=${SBEA_REID_VARIANT:-forward_fill}
coordinate_order=${SBEA_REID_COORDINATE_TRACK_ORDER:-}
output="$store/outputs/official_minimal/rec11/reid_linux_official_masks_30s_${variant}"
log="$store/logs/run_reid_rec11_official_masks_30s_${variant}.log"
status="$store/logs/run_reid_rec11_official_masks_30s_${variant}.status"
pid="$store/logs/run_reid_rec11_official_masks_30s_${variant}.pid"
reconstruction=${SBEA_REID_RECONSTRUCTION:-$store/outputs/official_minimal/rec11/reconstruction_30s/rec11-A1A2-20220803-reconstruction.npz}
checkpoint="$store/models/official/fig3/id_50cm/reidmodel-body-test20220803-multi-True-effnet.pt"

if [[ -e "$output/identity_summary.json" ]]; then
    echo "Refusing to overwrite identity result: $output" >&2
    exit 3
fi
mkdir -p "$output" "$store/logs"
echo "$$" > "$pid"
trap 'result=$?; echo "$result" > "$status"' EXIT
cd "$repo"
coordinate_args=()
if [[ -n "$coordinate_order" ]]; then
    coordinate_args=(--coordinate-track-order "$coordinate_order")
fi
/home/miniconda3/envs/sbea/bin/python scripts/predict_reid_tracks.py \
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
    --reconstruction-npz "$reconstruction" \
    --checkpoint "$checkpoint" \
    --animal-ids A1,A2 \
    --identity-correction official_forward_fill \
    "${coordinate_args[@]}" \
    --output-dir "$output" \
    --output-stem rec11-A1A2-20220803-model-forward-fill \
    --device cuda:0 \
    --batch-size 32 \
    --reference-csv "$data/rec11-A1A2-20220803-corrpredid.csv" \
    --official-id3d "$data/rec11-A1A2-20220803-id3d.mat" \
    > "$log" 2>&1
