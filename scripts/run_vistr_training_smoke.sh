#!/usr/bin/env bash
set -u

repo=/home/wk_workspace/code/SBeA
dataset=/mnt/nas/rat_analyze/SBeA/data/fixtures/vistr_rec11_camera0_9f
checkpoint=/mnt/nas/rat_analyze/SBeA/models/official/fig2/vistr/checkpoint0014.pth
output=/mnt/nas/rat_analyze/SBeA/outputs/regression/vistr_training_smoke_1sample
logs=/mnt/nas/rat_analyze/SBeA/logs
log="$logs/run_vistr_training_smoke_1sample.log"
status="$logs/run_vistr_training_smoke_1sample.status"
pid="$logs/run_vistr_training_smoke_1sample.pid"

if [[ -e "$output/training_summary.json" ]]; then
    echo "Refusing to overwrite VisTR training smoke test: $output" >&2
    exit 3
fi
mkdir -p "$output" "$logs"
echo "$$" > "$pid"
cd "$repo" || exit 4
/usr/bin/time -f "wall=%e maxrss_kb=%M" \
    /home/miniconda3/envs/sbea/bin/python scripts/train_vistr.py \
        --repo "$repo" \
        --dataset-root "$dataset" \
        --initial-checkpoint "$checkpoint" \
        --output-dir "$output" \
        --device cuda:0 \
        --epochs 1 \
        --batch-size 1 \
        --workers 0 \
        --maximum-samples 1 \
        > "$log" 2>&1
result=$?
echo "$result" > "$status"
exit "$result"
