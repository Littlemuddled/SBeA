#!/usr/bin/env bash
set -u

repo=/home/wk_workspace/code/SBeA
root=/mnt/nas/rat_analyze/SBeA/outputs/official_minimal/fig4_behavior
l1="$root/python_l1"
initial="$root/python_l2_initial_k20_full"
aca="$root/python_l2_aca_k20_full"
logs=/mnt/nas/rat_analyze/SBeA/logs
run_log="$logs/run_official_behavior_l2_k20_full.log"
status="$logs/run_official_behavior_l2_k20_full.status"
pid="$logs/run_official_behavior_l2_k20_full.pid"

if [[ -e "$aca/l2_summary.json" ]]; then
    echo "Refusing to overwrite existing full k=20 ACA result: $aca" >&2
    exit 3
fi
for modality in movement speed distance; do
    if [[ ! -s "$l1/l1_${modality}.npz" ]]; then
        echo "Missing official-record Python L1 input: $l1/l1_${modality}.npz" >&2
        exit 4
    fi
done

mkdir -p "$initial" "$aca" "$logs"
echo "$$" > "$pid"
cd "$repo" || exit 5
{
    echo "stage=l2_initial started=$(date --iso-8601=seconds)"
    /home/miniconda3/envs/sbea/bin/python scripts/initialize_behavior_l2.py \
        --l1-dir "$l1" \
        --output-dir "$initial" \
        --cluster-count 20 \
        --minimum-length 3 \
        --maximum-length 12 \
        --kernel-sigma 30 \
        --kmeans-repetitions 50 \
        --random-seed 1234
    result=$?
    if [[ $result -ne 0 ]]; then
        echo "stage=l2_initial result=$result"
        echo "$result" > "$status"
        exit "$result"
    fi
    echo "stage=aca started=$(date --iso-8601=seconds)"
    /home/miniconda3/envs/sbea/bin/python scripts/refine_behavior_l2_aca.py \
        --l1-dir "$l1" \
        --initial-dir "$initial" \
        --output-dir "$aca" \
        --cluster-count 20 \
        --maximum-length 12 \
        --maximum-iterations 30
    result=$?
    echo "stage=aca result=$result finished=$(date --iso-8601=seconds)"
    echo "$result" > "$status"
    exit "$result"
} > "$run_log" 2>&1
