#!/usr/bin/env bash
set -u

repo=/home/wk_workspace/code/SBeA
store=/mnt/nas/rat_analyze/SBeA
features="$store/data/official_minimal/fig4_behavior/social_struct/M1_M2_rec18-M1M2-20221108_social_struct.mat"
l2="$store/outputs/official_minimal/fig4_behavior/python_l2_aca_k20_full_official_semantics_gpu/l2_segments.csv"
output="$store/outputs/official_minimal/fig4_behavior/python_behavior_map_k20_full"
log="$store/logs/run_official_behavior_map_k20_full.log"
status="$store/logs/run_official_behavior_map_k20_full.status"
pid="$store/logs/run_official_behavior_map_k20_full.pid"

if [[ -e "$output/behavior_summary.json" ]]; then
    echo "Refusing to overwrite existing full behavior map: $output" >&2
    exit 3
fi
if [[ ! -s "$features" || ! -s "$l2" ]]; then
    echo "Missing social feature MAT or L2 segment CSV" >&2
    exit 4
fi
mkdir -p "$output" "$store/logs"
echo "$$" > "$pid"
cd "$repo" || exit 5
/usr/bin/time -f "wall=%e maxrss_kb=%M" \
    /home/miniconda3/envs/sbea/bin/python scripts/map_behavior_from_l2.py \
        --social-features "$features" \
        --l2-segments "$l2" \
        --output-dir "$output" \
        --random-seed 42 \
        --frame-neighbors 199 \
        --module-neighbors 199 \
        --umap-min-dist 0.051 \
        --dtak-sigma 1.0 \
        --density-precision 0.01 \
        --density-sigma 24 \
        --parameter-scope "official 27000-frame k=20 Python reconstruction" \
        > "$log" 2>&1
result=$?
echo "$result" > "$status"
exit "$result"
