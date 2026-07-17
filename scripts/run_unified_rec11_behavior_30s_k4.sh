#!/usr/bin/env bash
set -u

repo=/home/wk_workspace/code/SBeA
output=/mnt/nas/rat_analyze/SBeA/outputs/regression/unified_rec11_behavior_30s_k4
source_features=/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/rec11/reid_linux_official_masks_30s/social_features
log_root=/mnt/nas/rat_analyze/SBeA/logs
log_path="$log_root/run_unified_behavior_30s_k4.log"
status_path="$log_root/run_unified_behavior_30s_k4.status"
pid_path="$log_root/run_unified_behavior_30s_k4.pid"

mkdir -p "$output/stages/social_features" "$log_root"
if [[ -e "$output/stages/behavior_l1/status.json" ]]; then
    echo "Refusing to overwrite an existing behavior run: $output" >&2
    exit 3
fi
for name in social_features.npz social_features.mat social_features_summary.json; do
    if [[ ! -s "$source_features/$name" ]]; then
        echo "Missing source feature artifact: $source_features/$name" >&2
        exit 4
    fi
    cp "$source_features/$name" "$output/stages/social_features/$name"
done

echo "$$" > "$pid_path"
cd "$repo" || exit 5
/home/miniconda3/envs/sbea/bin/python scripts/run_pipeline.py \
    --config configs/official_rec11_30s_behavior_k4.yaml \
    > "$log_path" 2>&1
result=$?
echo "$result" > "$status_path"
exit "$result"
