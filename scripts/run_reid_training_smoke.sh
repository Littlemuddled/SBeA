#!/usr/bin/env bash
set -u

repo=/home/wk_workspace/code/SBeA
output=/mnt/nas/rat_analyze/SBeA/outputs/regression/reid_training_smoke_a1_a2
logs=/mnt/nas/rat_analyze/SBeA/logs
status="$logs/run_reid_training_smoke_a1_a2.status"
pid="$logs/run_reid_training_smoke_a1_a2.pid"
log="$logs/run_reid_training_smoke_a1_a2.log"

if [[ -e "$output/training_summary.json" ]]; then
    echo "Refusing to overwrite ReID training smoke test: $output" >&2
    exit 3
fi
mkdir -p "$output" "$logs"
echo "$$" > "$pid"
cd "$repo" || exit 4
{
    /home/miniconda3/envs/sbea/bin/python scripts/build_reid_manifest.py \
        --source-root /mnt/nas/rat_analyze/SBeA/outputs/regression/reid_linux_a1_30f \
        --source-root /mnt/nas/rat_analyze/SBeA/outputs/regression/reid_linux_a2_30f \
        --output "$output/manifest.csv"
    result=$?
    if [[ $result -ne 0 ]]; then
        echo "$result" > "$status"
        exit "$result"
    fi
    /home/miniconda3/envs/sbea/bin/python scripts/train_reid.py \
        --manifest "$output/manifest.csv" \
        --output-dir "$output" \
        --device cuda:0 \
        --epochs 1 \
        --batch-size 8 \
        --workers 2 \
        --learning-rate 0.0001 \
        --initial-checkpoint /mnt/nas/rat_analyze/SBeA/models/official/fig3/id_50cm/reidmodel-body-test20220803-multi-True-effnet.pt \
        --freeze-backbone
    result=$?
    echo "$result" > "$status"
    exit "$result"
} > "$log" 2>&1
