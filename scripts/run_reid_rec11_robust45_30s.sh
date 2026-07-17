#!/usr/bin/env bash
set -e
store=/mnt/nas/rat_analyze/SBeA
export SBEA_REID_VARIANT=robust45_forward_fill_track_order10
export SBEA_REID_COORDINATE_TRACK_ORDER=1,0
export SBEA_REID_RECONSTRUCTION="$store/outputs/official_minimal/rec11/reconstruction_30s_robust45/rec11-A1A2-20220803-robust45-reconstruction.npz"
exec bash /home/wk_workspace/code/SBeA/scripts/run_reid_rec11_official_masks_30s_forward_fill.sh
