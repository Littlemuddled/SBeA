#!/usr/bin/env bash
set -e
export SBEA_REID_VARIANT=forward_fill_track_order10
export SBEA_REID_COORDINATE_TRACK_ORDER=1,0
exec bash /home/wk_workspace/code/SBeA/scripts/run_reid_rec11_official_masks_30s_forward_fill.sh
