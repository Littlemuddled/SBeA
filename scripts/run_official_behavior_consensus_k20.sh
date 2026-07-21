#!/usr/bin/env bash
set -uo pipefail

# 27,000帧公开长记录的多seed Mapper稳定化实验。每个seed仍完整执行官方式
# DTAK→UMAP→density/watershed；最后只对这些标签构造共分配共识，不用普通DTW替代DTAK。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
FEATURES="$DATA_ROOT/data/official_minimal/fig4_behavior/social_struct/M1_M2_rec18-M1M2-20221108_social_struct.mat"
L2="$DATA_ROOT/outputs/official_minimal/fig4_behavior/python_l2_aca_k20_full_official_semantics_gpu/l2_segments.csv"
OUTPUT_ROOT="$DATA_ROOT/outputs/official_minimal/fig4_behavior/python_behavior_consensus_k20_seeds42_46_20260719"
LOG="$DATA_ROOT/logs/run_official_behavior_consensus_k20_seeds42_46_20260719.log"
STATUS="$DATA_ROOT/logs/run_official_behavior_consensus_k20_seeds42_46_20260719.status"
PID_FILE="$DATA_ROOT/logs/run_official_behavior_consensus_k20_seeds42_46_20260719.pid"

finish() {
  local code=$?
  printf '%s\n' "$code" > "$STATUS.tmp"
  mv "$STATUS.tmp" "$STATUS"
}
trap finish EXIT

cd "$REPO_ROOT"
mkdir -p "$OUTPUT_ROOT" "$(dirname "$LOG")"
rm -f "$STATUS"
printf '%s\n' "$$" > "$PID_FILE"
printf 'behavior_consensus_started=%s\n' "$(date --iso-8601=seconds)" >> "$LOG"
for required in "$FEATURES" "$L2"; do
  if [[ ! -s "$required" ]]; then
    printf 'missing_behavior_consensus_input=%s\n' "$required" >> "$LOG"
    exit 3
  fi
done

for seed in 42 43 44 45 46; do
  root="$OUTPUT_ROOT/seed$seed"
  summary="$root/behavior_summary.json"
  complete=1
  if [[ -s "$summary" ]]; then
    "$PYTHON" - "$summary" "$seed" "$FEATURES" "$L2" <<'PY'
import hashlib, json, sys
from pathlib import Path

summary=Path(sys.argv[1]); seed=int(sys.argv[2])
features=Path(sys.argv[3]).resolve(); l2=Path(sys.argv[4]).resolve()
value=json.loads(summary.read_text())
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as handle:
        while True:
            block=handle.read(4*1024*1024)
            if not block: break
            h.update(block)
    return h.hexdigest()
fingerprints=value.get('input_fingerprints', {})
ok=(
    value.get('frame_count') == 27000
    and value.get('module_count') == 2012
    and value.get('nan_count') == 0
    and value.get('parameters', {}).get('random_seed') == seed
    and Path(fingerprints.get('social_features', {}).get('path', '')).resolve() == features
    and Path(fingerprints.get('l2_segments', {}).get('path', '')).resolve() == l2
    and fingerprints.get('social_features', {}).get('sha256') == digest(features)
    and fingerprints.get('l2_segments', {}).get('sha256') == digest(l2)
    and all((summary.parent/name).is_file() and (summary.parent/name).stat().st_size > 0
            for name in value.get('output_files', []))
)
raise SystemExit(0 if ok else 1)
PY
    complete=$?
  fi
  if [[ "$complete" == "0" ]]; then
    printf 'resume_validated_seed=%s\n' "$seed" >> "$LOG"
    continue
  fi
  if [[ -d "$root" ]] && find "$root" -mindepth 1 -print -quit | grep -q .; then
    printf 'refusing_nonempty_incomplete_seed_root=%s\n' "$root" >> "$LOG"
    exit 3
  fi
  mkdir -p "$root"
  /usr/bin/time -v "$PYTHON" -m sbea_linux.behavior.atlas_cli \
    --social-features "$FEATURES" \
    --l2-segments "$L2" \
    --output-dir "$root" \
    --random-seed "$seed" \
    --frame-neighbors 199 \
    --module-neighbors 199 \
    --umap-min-dist 0.051 \
    --dtak-sigma 1.0 \
    --density-precision 0.01 \
    --density-sigma 24 \
    --parameter-scope "official 27000-frame k=20 consensus member seed=$seed" \
    >> "$LOG" 2>&1 || exit $?
  printf 'behavior_consensus_member_finished=%s seed=%s\n' \
    "$(date --iso-8601=seconds)" "$seed" >> "$LOG"
done

consensus="$OUTPUT_ROOT/consensus"
if [[ -e "$consensus/behavior_consensus_summary.json" ]]; then
  printf 'refusing_to_overwrite_existing_consensus=%s\n' "$consensus" >> "$LOG"
  exit 3
fi
mkdir -p "$consensus"
/usr/bin/time -v "$PYTHON" scripts/build_behavior_consensus.py \
  --map-root "$OUTPUT_ROOT/seed42" \
  --map-root "$OUTPUT_ROOT/seed43" \
  --map-root "$OUTPUT_ROOT/seed44" \
  --map-root "$OUTPUT_ROOT/seed45" \
  --map-root "$OUTPUT_ROOT/seed46" \
  --output-dir "$consensus" \
  --embedding-seed 0 \
  --embedding-neighbors 199 \
  --embedding-min-dist 0.051 \
  --maximum-modules 5000 \
  --minimum-mean-member-ari 0.5 \
  --minimum-leave-one-out-ari 0.9 \
  >> "$LOG" 2>&1
consensus_code=$?
printf 'behavior_consensus_finished=%s status=%s summary=%s\n' \
  "$(date --iso-8601=seconds)" "$consensus_code" \
  "$consensus/behavior_consensus_summary.json" >> "$LOG"
exit "$consensus_code"
