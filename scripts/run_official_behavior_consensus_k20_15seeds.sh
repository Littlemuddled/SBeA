#!/usr/bin/env bash
# 公开27,000帧行为数据的15随机种子共识复测；不修改官方单seed算法和0.9门禁。
set -uo pipefail

REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
FIRST_ROOT="$DATA_ROOT/outputs/official_minimal/fig4_behavior/python_behavior_consensus_k20_seeds42_46_20260719"
SECOND_ROOT="$DATA_ROOT/outputs/official_minimal/fig4_behavior/python_behavior_consensus_k20_seeds42_50_20260719"
OUTPUT_ROOT="$DATA_ROOT/outputs/official_minimal/fig4_behavior/python_behavior_consensus_k20_seeds42_56_20260720"
LOG="$DATA_ROOT/logs/run_official_behavior_consensus_k20_seeds42_56_20260720.log"
STATUS="$DATA_ROOT/logs/run_official_behavior_consensus_k20_seeds42_56_20260720.status"
SOCIAL="$DATA_ROOT/data/official_minimal/fig4_behavior/social_struct/M1_M2_rec18-M1M2-20221108_social_struct.mat"
SEGMENTS="$DATA_ROOT/outputs/official_minimal/fig4_behavior/python_l2_aca_k20_full_official_semantics_gpu/l2_segments.csv"

finish() {
  local code=$?
  printf '%s\n' "$code" > "$STATUS.tmp"
  mv "$STATUS.tmp" "$STATUS"
}
trap finish EXIT

cd "$REPO_ROOT" || exit 3
mkdir -p "$OUTPUT_ROOT" "$(dirname "$LOG")"
rm -f "$STATUS"
exec >>"$LOG" 2>&1
printf 'behavior_consensus_15seed_started=%s seeds=42-56 threshold=0.9\n' \
  "$(date --iso-8601=seconds)"

member_root() {
  local seed="$1"
  if (( seed <= 46 )); then
    printf '%s/seed%s\n' "$FIRST_ROOT" "$seed"
  elif (( seed <= 50 )); then
    printf '%s/seed%s\n' "$SECOND_ROOT" "$seed"
  else
    printf '%s/seed%s\n' "$OUTPUT_ROOT" "$seed"
  fi
}

validate_member() {
  local root="$1"
  local seed="$2"
  "$PYTHON" - "$root" "$seed" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
seed = int(sys.argv[2])
summary_path = root / "behavior_summary.json"
clusters = root / "clusters.csv"
dtak = root / "dtak_similarity.npy"
if not summary_path.is_file():
    raise SystemExit(1)
summary = json.loads(summary_path.read_text(encoding="utf-8"))
valid = (
    summary.get("parameters", {}).get("random_seed") == seed
    and summary.get("frame_count") == 27000
    and summary.get("module_count") == 2012
    and summary.get("nan_count") == 0
    and int(summary.get("cluster_count", 0)) >= 2
    and clusters.is_file() and clusters.stat().st_size > 0
    and dtak.is_file() and dtak.stat().st_size > 0
)
raise SystemExit(0 if valid else 1)
PY
}

# 42--50已完成且逐项验证；只计算新增的51--56。若某个新增成员中断，重跑会先验证后恢复。
for seed in $(seq 42 56); do
  member="$(member_root "$seed")"
  if validate_member "$member" "$seed"; then
    printf 'behavior_consensus_member_validated=%s seed=%s\n' "$member" "$seed"
    continue
  fi
  if (( seed <= 50 )); then
    printf 'existing_behavior_member_invalid=%s seed=%s\n' "$member" "$seed"
    exit 3
  fi
  mkdir -p "$member"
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
    printf 'behavior_consensus_member_failed=%s seed=%s\n' "$code" "$seed"
    exit "$code"
  fi
  if ! validate_member "$member" "$seed"; then
    printf 'behavior_consensus_member_validation_failed=3 seed=%s\n' "$seed"
    exit 3
  fi
  printf 'behavior_consensus_member_finished=%s seed=%s\n' \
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
for seed in $(seq 42 56); do
  command+=(--map-root "$(member_root "$seed")")
done

/usr/bin/time -v "${command[@]}"
code=$?
printf 'behavior_consensus_15seed_finished=%s status=%s summary=%s\n' \
  "$(date --iso-8601=seconds)" "$code" \
  "$OUTPUT_ROOT/consensus/behavior_consensus_summary.json"
exit "$code"
