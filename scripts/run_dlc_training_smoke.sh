#!/usr/bin/env bash
set -u

repo=/home/wk_workspace/code/SBeA
store=/mnt/nas/rat_analyze/SBeA
output="$store/outputs/regression/dlc_training_smoke"
log="$store/logs/run_dlc_training_smoke.log"
status="$store/logs/run_dlc_training_smoke.status"
pid="$store/logs/run_dlc_training_smoke.pid"
video="$store/data/official_minimal/fig2_pose_tracking_rec11/rec11-A1A2-20220803-camera-0.avi"
pose="$store/outputs/regression/unified_rec11_9frames_model_identity/stages/pose2d/camera-0/dlc_video_poses.npz"
masks="$store/outputs/regression/unified_rec11_9frames_model_identity/stages/segmentation/camera-0/rec11-A1A2-20220803-camera-0-correctedresult.json"
official="$store/models/official/fig2/dlc/snapshot-1030000"

if find "$output" -name sbea_dlc_training_summary.json -print -quit 2>/dev/null | grep -q .; then
    echo "Refusing to overwrite completed DLC smoke result: $output" >&2
    exit 3
fi
for source in "$video" "$pose" "$masks" "${official}.index"; do
    if [[ ! -s "$source" ]]; then
        echo "Missing DLC smoke input: $source" >&2
        exit 4
    fi
done
mkdir -p "$output" "$store/logs"
echo "$$" > "$pid"
export LD_LIBRARY_PATH=/home/miniconda3/envs/sbea/lib:/home/miniconda3/envs/sbea/lib/python3.9/site-packages/torch/lib:/home/miniconda3/envs/sbea/lib/python3.9/site-packages/nvidia/cudnn/lib:/home/miniconda3/envs/sbea/lib/python3.9/site-packages/nvidia/cublas/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
cd "$repo" || exit 5
{
    /home/miniconda3/envs/sbea/bin/python scripts/build_dlc_training_project.py \
        --video "$video" \
        --pose-npz "$pose" \
        --output-dir "$output" \
        --project-name sbea_pose \
        --scorer smoke \
        --maximum-frames 9 \
        --crop-size 320 \
        --training-fraction 0.8 \
        --create-training-dataset
    result=$?
    if [[ $result -ne 0 ]]; then
        echo "$result" > "$status"
        exit "$result"
    fi
    config=$(find "$output" -name config.yaml -print -quit)
    /usr/bin/time -f "train_wall=%e train_maxrss_kb=%M" \
        /home/miniconda3/envs/sbea/bin/python scripts/train_dlc.py \
            --config "$config" \
            --initial-checkpoint-prefix "$official" \
            --max-iterations 1 \
            --display-iterations 1 \
            --save-iterations 1 \
            --gpu 0
    result=$?
    if [[ $result -ne 0 ]]; then
        echo "$result" > "$status"
        exit "$result"
    fi
    latest_index=$(find "$output" -path '*/train/snapshot-*.index' -print | sort -V | tail -1)
    latest=${latest_index%.index}
    /home/miniconda3/envs/sbea/bin/python scripts/run_official_dlc_video.py \
        --checkpoint-prefix "$latest" \
        --video "$video" \
        --segmentation-json "$masks" \
        --output-dir "$output/trained_checkpoint_inference_2f" \
        --max-frames 2 \
        --batch-size 1 \
        --crop-size 320
    result=$?
    echo "$result" > "$status"
    exit "$result"
} > "$log" 2>&1
