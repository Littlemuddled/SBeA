#!/usr/bin/env bash
# 公开27,000帧行为数据的9随机种子共识稳定性复测。
set -uo pipefail

REPO_ROOT="/home/wk_workspace/code/SBeA"
PYTHON="/home/miniconda3/envs/sbea/bin/python"
DATA_ROOT="/mnt/nas/rat_analyze/SBeA"
SOURCE_ROOT="$DATA_ROOT/outputs/official_minimal/fig4_behavior/python_behavior_consensus_k20_seeds42_46_20260719"
OUTPUT_ROOT="$DATA_ROOT/outputs/official_minimal/fig4_behavior/python_behavior_consensus_k20_seeds42_50_20260719"
LOG="$DATA_ROOT/logs/run_official_behavior_consensus_k20_seeds42_50_20260719.log"
STATUS="$DATA_ROOT/logs/run_official_behavior_consensus_k20_seeds42_50_20260719.status"
SOCIAL="$DATA_ROOT/data/official_minimal/fig4_behavior/social_struct/M1_M2_rec18-M1M2-20221108_social_struct.mat"
SEGMENTS="$DATA_ROOT/outputs/official_minimal/fig4_behavior/python_l2_aca_k20_full_official_semantics_gpu/l2_segments.csv"

mkdir -p "$OUTPUT_ROOT" "$(dirname "$LOG")"
cd "$REPO_ROOT" || exit 3
exec > >(tee -a "$LOG") 2>&1
printf 'behavior_consensus_9seed_started=%s\n' "$(date --iso-8601=seconds)"

for seed in 47 48 49 50; do
  member="$OUTPUT_ROOT/seed${seed}"
  /usr/bin/time -v "$PYTHON" -m sbea_linux.behavior.atlas_cli \
    --social-features "$SOCIAL" \
    --l2-segments "$SEGMENTS" \
    --output-dir "$member" \
    --random-seed "$seed" \
    --frame-neighbors 199 \
    --module-neighbors 199 \
    --umap-min-dist 0.051 \
    --dtak-sigma 1.0 \
    --density-precision 0.01 \
    --density-sigma 24 \
    --parameter-scope "official 27000-frame k=20 consensus member seed=$seed"
  code=$?
  if [[ "$code" != "0" ]]; then
    printf '%s\n' "$code" > "$STATUS"
    exit "$code"
  fi
  printf 'behavior_consensus_9seed_member_finished=%s seed=%s\n' \
    "$(date --iso-8601=seconds)" "$seed"
done

command=(
  "$PYTHON" -m sbea_linux.behavior.consensus_cli
  --output-dir "$OUTPUT_ROOT/consensus"
  --embedding-seed 0
  --embedding-neighbors 199
  --embedding-min-dist 0.051
  --maximum-modules 5000
  --minimum-mean-member-ari 0.5
  --minimum-leave-one-out-ari 0.9
)
for seed in 42 43 44 45 46; do
  command+=(--map-root "$SOURCE_ROOT/seed${seed}")
done
for seed in 47 48 49 50; do
  command+=(--map-root "$OUTPUT_ROOT/seed${seed}")
done

/usr/bin/time -v "${command[@]}"
code=$?
printf '%s\n' "$code" > "$STATUS"
printf 'behavior_consensus_9seed_finished=%s status=%s summary=%s\n' \
  "$(date --iso-8601=seconds)" "$code" \
  "$OUTPUT_ROOT/consensus/behavior_consensus_summary.json"
exit "$code"
