#!/usr/bin/env bash
set -e
store=/mnt/nas/rat_analyze/SBeA
export SBEA_BEHAVIOR_BASE="$store/outputs/official_minimal/rec11/reid_linux_official_masks_30s_robust45_forward_fill_track_order10"
export SBEA_BEHAVIOR_SCOPE="robust45 rec11 model-id3d; explicit 30-second k=4 adaptation"
export SBEA_BEHAVIOR_RUN_NAME=robust45_model_id3d_behavior_k4
exec bash /home/wk_workspace/code/SBeA/scripts/run_improved_id3d_behavior_k4.sh
