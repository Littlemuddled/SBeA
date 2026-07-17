#!/usr/bin/env bash
set -u

repo=/home/wk_workspace/code/SBeA
data=/mnt/nas/rat_analyze/SBeA/data/official_minimal/fig2_pose_tracking_rec11
models=/mnt/nas/rat_analyze/SBeA/models/official/fig2
output=/mnt/nas/rat_analyze/SBeA/outputs/regression/source_offset_camera0_start9
logs=/mnt/nas/rat_analyze/SBeA/logs
run_log="$logs/run_source_offset_camera0_start9.log"
status="$logs/run_source_offset_camera0_start9.status"
pid="$logs/run_source_offset_camera0_start9.pid"
video="$data/rec11-A1A2-20220803-camera-0.avi"

if [[ -e "$output/pose/dlc_video_summary.json" ]]; then
    echo "Refusing to overwrite source-offset regression: $output" >&2
    exit 3
fi
mkdir -p "$output/segmentation" "$output/pose" "$logs"
echo "$$" > "$pid"
cd "$repo" || exit 4
{
    /home/miniconda3/envs/sbea/bin/python scripts/run_official_vistr_video.py \
        --repo "$repo" \
        --checkpoint "$models/vistr/checkpoint0014.pth" \
        --video "$video" \
        --output-dir "$output/segmentation" \
        --device cuda:0 \
        --start-frame 9 \
        --max-frames 9
    result=$?
    if [[ $result -ne 0 ]]; then
        echo "$result" > "$status"
        exit "$result"
    fi
    /home/miniconda3/envs/sbea/bin/python scripts/run_official_dlc_video.py \
        --checkpoint-prefix "$models/dlc/snapshot-1030000" \
        --video "$video" \
        --segmentation-json "$output/segmentation/rec11-A1A2-20220803-camera-0-correctedresult.json" \
        --output-dir "$output/pose" \
        --start-frame 9 \
        --max-frames 9 \
        --batch-size 1 \
        --keypoint-names nose,left_ear,right_ear,neck,left_front_limb,right_front_limb,left_hind_limb,right_hind_limb,left_front_claw,right_front_claw,left_hind_claw,right_hind_claw,back,root_tail,mid_tail,tip_tail
    result=$?
    echo "$result" > "$status"
    exit "$result"
} > "$run_log" 2>&1
