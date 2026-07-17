#!/usr/bin/env bash
set -e
set -o pipefail

repo=/home/wk_workspace/code/SBeA
store=/mnt/nas/rat_analyze/SBeA
data="$store/data/official_minimal/fig2_pose_tracking_rec11"
poses="$store/outputs/official_minimal/rec11/dlc_video_30s"
output="$store/outputs/official_minimal/rec11/reconstruction_30s_robust45"
log="$store/logs/run_reconstruct_official_30s_robust45.log"
status="$store/logs/run_reconstruct_official_30s_robust45.status"
pid="$store/logs/run_reconstruct_official_30s_robust45.pid"

if [[ -e "$output/rec11-A1A2-20220803-robust45-reconstruction-summary.json" ]]; then
    echo "Refusing to overwrite robust reconstruction: $output" >&2
    exit 3
fi
mkdir -p "$output" "$store/logs"
echo "$$" > "$pid"
trap 'result=$?; echo "$result" > "$status"' EXIT
cd "$repo"
/usr/bin/time -f "wall=%e maxrss_kb=%M" \
    /home/miniconda3/envs/sbea/bin/python scripts/reconstruct_official_30s.py \
        --pose-root "$poses" \
        --calibration "$data/rec11-A1A2-20220803-caliParas.mat" \
        --corrected-identity-csv "$data/rec11-A1A2-20220803-corrpredid.csv" \
        --official-id3d "$data/rec11-A1A2-20220803-id3d.mat" \
        --output-dir "$output" \
        --output-stem rec11-A1A2-20220803-robust45 \
        --score-threshold 0.5 \
        --triangulation-mode robust_subset \
        --robust-reprojection-threshold-px 45 \
        --robust-min-views 2 \
        --max-mean-reprojection 100 \
        > "$log" 2>&1
