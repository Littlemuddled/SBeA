#!/usr/bin/env bash
set -e
set -o pipefail

repo=/home/wk_workspace/code/SBeA
store=/mnt/nas/rat_analyze/SBeA
base=${SBEA_BEHAVIOR_BASE:-$store/outputs/official_minimal/rec11/reid_linux_official_masks_30s_forward_fill_track_order10}
id3d=${SBEA_BEHAVIOR_ID3D:-$base/rec11-A1A2-20220803-model-forward-fill-id3d.mat}
social="$base/social_features"
l1="$base/behavior_l1_k4"
initial="$base/behavior_l2_initial_k4"
aca="$base/behavior_l2_aca_k4"
mapping="$base/behavior_map_k4"
run_name=${SBEA_BEHAVIOR_RUN_NAME:-improved_id3d_behavior_k4}
log="$store/logs/run_${run_name}.log"
status="$store/logs/run_${run_name}.status"
pid="$store/logs/run_${run_name}.pid"

if [[ -e "$mapping/behavior_summary.json" ]]; then
    echo "Refusing to overwrite improved-id3d behavior result: $mapping" >&2
    exit 3
fi
mkdir -p "$store/logs"
echo "$$" > "$pid"
trap 'result=$?; echo "$result" > "$status"' EXIT
cd "$repo"
{
    /home/miniconda3/envs/sbea/bin/python scripts/build_social_features.py \
        --id3d "$id3d" --output-dir "$social" --fps 30 \
        --animal-count 2 --keypoint-count 16 --center-keypoint 12 \
        --scale-keypoint 13 --target-length 25 --speed-smoothing-span 30
    /home/miniconda3/envs/sbea/bin/python scripts/decompose_behavior_l1.py \
        --social-features "$social/social_features.npz" --output-dir "$l1" \
        --neighbors 80 --umap-min-dist 0.3 --cluster-count 96 \
        --kmeans-repetitions 50 --maximum-segment-length 5 \
        --batch-length 9000 --random-seed 1234
    /home/miniconda3/envs/sbea/bin/python scripts/initialize_behavior_l2.py \
        --l1-dir "$l1" --output-dir "$initial" --cluster-count 4 \
        --minimum-length 3 --maximum-length 12 --kernel-sigma 30 \
        --kmeans-repetitions 50 --random-seed 1234
    /home/miniconda3/envs/sbea/bin/python scripts/refine_behavior_l2_aca.py \
        --l1-dir "$l1" --initial-dir "$initial" --output-dir "$aca" \
        --cluster-count 4 --maximum-length 12 --maximum-iterations 30 \
        --device cuda:0 --require-convergence
    /home/miniconda3/envs/sbea/bin/python scripts/map_behavior_from_l2.py \
        --social-features "$social/social_features.npz" \
        --l2-segments "$aca/l2_segments.csv" --output-dir "$mapping" \
        --random-seed 42 --frame-neighbors 199 --module-neighbors 199 \
        --umap-min-dist 0.051 --dtak-sigma 1 --density-precision 0.01 \
        --density-sigma 24 \
        --parameter-scope "${SBEA_BEHAVIOR_SCOPE:-improved rec11 model-id3d; explicit 30-second k=4 adaptation}"
} > "$log" 2>&1
