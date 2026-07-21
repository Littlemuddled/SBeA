#!/usr/bin/env bash
# 九个单seed结果的“众数簇数=9”消融；成员结果只读复用，不重跑官方Mapper。
set -uo pipefail

REPO_ROOT="/home/wk_workspace/code/SBeA"
PYTHON="/home/miniconda3/envs/sbea/bin/python"
DATA_ROOT="/mnt/nas/rat_analyze/SBeA"
FIRST_ROOT="$DATA_ROOT/outputs/official_minimal/fig4_behavior/python_behavior_consensus_k20_seeds42_46_20260719"
SECOND_ROOT="$DATA_ROOT/outputs/official_minimal/fig4_behavior/python_behavior_consensus_k20_seeds42_50_20260719"
OUTPUT_ROOT="$SECOND_ROOT/consensus_mode_cluster_count_9"
LOG="$DATA_ROOT/logs/run_official_behavior_consensus_k20_mode9_20260719.log"
STATUS="$DATA_ROOT/logs/run_official_behavior_consensus_k20_mode9_20260719.status"

cd "$REPO_ROOT" || exit 3
command=(
  "$PYTHON" -m sbea_linux.behavior.consensus_cli
  --output-dir "$OUTPUT_ROOT"
  --cluster-count 9
  --embedding-seed 0
  --embedding-neighbors 199
  --embedding-min-dist 0.051
  --maximum-modules 5000
  --minimum-mean-member-ari 0.5
  --minimum-leave-one-out-ari 0.9
)
for seed in 42 43 44 45 46; do
  command+=(--map-root "$FIRST_ROOT/seed${seed}")
done
for seed in 47 48 49 50; do
  command+=(--map-root "$SECOND_ROOT/seed${seed}")
done

printf 'behavior_consensus_mode9_started=%s rule=mode_of_nine_single_seed_cluster_counts\n' \
  "$(date --iso-8601=seconds)" >> "$LOG"
/usr/bin/time -v "${command[@]}" >> "$LOG" 2>&1
code=$?
printf '%s\n' "$code" > "$STATUS"
printf 'behavior_consensus_mode9_finished=%s status=%s summary=%s\n' \
  "$(date --iso-8601=seconds)" "$code" "$OUTPUT_ROOT/behavior_consensus_summary.json" >> "$LOG"
exit "$code"
