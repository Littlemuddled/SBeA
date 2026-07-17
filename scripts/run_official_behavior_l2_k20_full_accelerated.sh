#!/usr/bin/env bash
set -u

repo=/home/wk_workspace/code/SBeA
root=/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/fig4_behavior
l1="$root/python_l1"
initial="$root/python_l2_initial_k20_full"
output="$root/python_l2_aca_k20_full_official_semantics_gpu"
logs=/mnt/nas/rat_analyze/SBeA/logs
log="$logs/run_official_behavior_l2_k20_full_official_semantics_gpu.log"
status="$logs/run_official_behavior_l2_k20_full_official_semantics_gpu.status"
pid="$logs/run_official_behavior_l2_k20_full_official_semantics_gpu.pid"

if [[ -e "$output/l2_summary.json" ]]; then
    echo "Refusing to overwrite accelerated k=20 result: $output" >&2
    exit 3
fi
for modality in movement speed distance; do
    if [[ ! -s "$l1/l1_${modality}.npz" || ! -s "$initial/l2_initial_${modality}.npz" ]]; then
        echo "Missing full-record input for modality: $modality" >&2
        exit 4
    fi
done
mkdir -p "$output" "$logs"
echo "$$" > "$pid"
cd "$repo" || exit 5
/usr/bin/time -f "wall=%e maxrss_kb=%M" \
    /home/miniconda3/envs/sbea/bin/python scripts/refine_behavior_l2_aca.py \
        --l1-dir "$l1" \
        --initial-dir "$initial" \
        --output-dir "$output" \
        --cluster-count 20 \
        --maximum-length 12 \
        --maximum-iterations 30 \
        --device cuda:0 \
        > "$log" 2>&1
result=$?
echo "$result" > "$status"
exit "$result"
