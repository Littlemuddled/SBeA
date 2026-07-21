#!/usr/bin/env bash
set -euo pipefail

# 首轮三协议真实过拟合后，使用同一50cm时间隔离协议做可审计修复。
# 本任务等待忠实VisTR释放GPU，但不依赖VisTR是否通过质量门禁；不覆盖原实验目录。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
VIS_PID_FILE="$DATA_ROOT/logs/vistr_faithful_full_20260719.pid"
LOG="$DATA_ROOT/logs/reid_repair_ablation_20260719.log"
STATUS="$DATA_ROOT/logs/reid_repair_ablation_20260719.status"
OUTPUT_ROOT="$DATA_ROOT/outputs/experiments/reid_repair_ablation_20260719"
MANIFEST="$DATA_ROOT/data/official_full/prepared/reid_protocols/50cm_temporal_80_20/manifest.csv"
IMAGENET_PRIMARY="$DATA_ROOT/models/backbones/efficientnet-b4-6ed6700e.pth"
IMAGENET_RECOVERED="$DATA_ROOT/models/backbones/recovered_20260720/efficientnet-b4-6ed6700e.recovered-20260720.pth"
if [[ -n "${SBEA_REID_IMAGENET_CHECKPOINT:-}" ]]; then
  IMAGENET="$SBEA_REID_IMAGENET_CHECKPOINT"
elif [[ -r "$IMAGENET_RECOVERED" ]]; then
  IMAGENET="$IMAGENET_RECOVERED"
else
  IMAGENET="$IMAGENET_PRIMARY"
fi
MONITOR_ROOT="$OUTPUT_ROOT/monitoring"
MONITOR_STOP="$MONITOR_ROOT/resource_monitor.stop"
MONITOR_PID=""

finish() {
  local final_status=$?
  set +e
  if [[ -n "$MONITOR_PID" ]]; then
    touch "$MONITOR_STOP"
    wait "$MONITOR_PID"
    local monitor_code=$?
    MONITOR_PID=""
    if [[ "$monitor_code" != "0" && "$final_status" == "0" ]]; then
      final_status="$monitor_code"
    fi
    if [[ "$monitor_code" == "0" && -s "$MONITOR_ROOT/resource_samples.csv" ]]; then
      "$PYTHON" scripts/summarize_resources.py \
        --input-csv "$MONITOR_ROOT/resource_samples.csv" \
        --output-dir "$MONITOR_ROOT"
      local summary_code=$?
      if [[ "$summary_code" != "0" && "$final_status" == "0" ]]; then
        final_status="$summary_code"
      fi
    fi
  fi
  printf '%s\n' "$final_status" > "$STATUS.tmp"
  mv "$STATUS.tmp" "$STATUS"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

exec >>"$LOG" 2>&1
cd "$REPO_ROOT"
mkdir -p "$OUTPUT_ROOT" "$MONITOR_ROOT"
rm -f "$STATUS"
printf 'reid_repair_wait_started=%s\n' "$(date --iso-8601=seconds)"
while [[ -s "$VIS_PID_FILE" ]]; do
  vis_pid="$(tr -d '[:space:]' < "$VIS_PID_FILE")"
  if [[ ! "$vis_pid" =~ ^[0-9]+$ ]] || ! kill -0 "$vis_pid" 2>/dev/null; then
    break
  fi
  sleep 60
done
printf 'reid_repair_gpu_available=%s\n' "$(date --iso-8601=seconds)"
# 旧50cm裁剪中有2586张权限为000；不修改旧文件，在GPU真正释放后切换到
# 从同一公开源视频重建且9000/9000逐图验收的新manifest。
MANIFEST="$DATA_ROOT/data/official_full/prepared/reid_protocols/50cm_temporal_80_20_rebuilt_20260720/manifest.csv"
PSEUDO_MARGIN20_ROOT="$DATA_ROOT/data/official_full/prepared/reid_social_pseudolabel_margin20_assembled_20260720"
PSEUDO_MARGIN1_ROOT="$DATA_ROOT/data/official_full/prepared/reid_social_pseudolabel_margin1_assembled_20260720"
PAPER_GATE="0.8370337477797514"
if [[ ! -s "$MANIFEST" ]]; then
  printf 'missing_rebuilt_reid_manifest=%s\n' "$MANIFEST"
  exit 3
fi
if [[ ! -r "$IMAGENET" ]]; then
  printf 'missing_or_unreadable_reid_imagenet=%s\n' "$IMAGENET"
  exit 3
fi
imagenet_digest="$(sha256sum "$IMAGENET" | awk '{print $1}')"
if [[ "$imagenet_digest" != "6ed6700e361e3878dc53f285f3df4abf9f39f6da23545cac065b7dc9467a8959" ]]; then
  printf 'reid_imagenet_sha256_mismatch=%s\n' "$imagenet_digest"
  exit 3
fi
printf 'reid_imagenet=%s sha256=%s\n' "$IMAGENET" "$imagenet_digest"
rm -f "$MONITOR_STOP" "$MONITOR_ROOT/resource_monitor.status"
"$PYTHON" scripts/monitor_resources.py \
  --output-csv "$MONITOR_ROOT/resource_samples.csv" \
  --project-root "$OUTPUT_ROOT" \
  --stop-file "$MONITOR_STOP" \
  --completion-status "$MONITOR_ROOT/resource_monitor.status" \
  --interval-seconds 10 &
MONITOR_PID=$!

run_variant() {
  local name="$1"
  local manifest="$2"
  shift 2
  local root="$OUTPUT_ROOT/$name"
  mkdir -p "$root"
  local training_complete=1
  if [[ -s "$root/training_summary.json" ]]; then
    "$PYTHON" - "$root/training_summary.json" "$manifest" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
manifest = Path(sys.argv[2]).resolve()
digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
fingerprint = summary.get("manifest_fingerprint", {})
valid = (
    summary.get("success") is True
    and summary.get("epochs") == 60
    and Path(fingerprint.get("path", "")).resolve() == manifest
    and fingerprint.get("size_bytes") == manifest.stat().st_size
    and fingerprint.get("sha256") == digest
)
raise SystemExit(0 if valid else 1)
PY
    training_complete=$?
  fi
  if [[ "$training_complete" != "0" ]]; then
    mode=(--imagenet-checkpoint "$IMAGENET")
    if [[ -s "$root/last_training_checkpoint.pt" ]]; then
      mode=(--resume-checkpoint "$root/last_training_checkpoint.pt")
    fi
    /usr/bin/time -v "$PYTHON" scripts/train_reid.py \
      --manifest "$manifest" --output-dir "$root" --device cuda:0 \
      --epochs 60 --batch-size 64 --workers 8 \
      --prefetch-factor 4 --checkpoint-every 5 \
      --amp --channels-last --allow-tf32 --cudnn-benchmark \
      --weight-decay 0.0001 --random-seed 20260719 \
      "${mode[@]}" "$@"
  else
    printf 'variant_resume_existing_validated=%s manifest=%s\n' "$name" "$manifest"
  fi
  "$PYTHON" scripts/evaluate_reid_manifest.py \
    --checkpoint "$root/best_model_state.pt" --manifest "$manifest" \
    --output-root "$root/evaluation" --device cuda:0 --batch-size 64 --workers 8 \
    --split-policy "repair ablation: 50cm temporal 24s train / 6s validation"
}

# A: 冻结ImageNet骨干，只训练身份头，避免小数据全量过拟合。
run_variant frozen_backbone \
  "$MANIFEST" \
  --learning-rate 0.001 --freeze-backbone --no-horizontal-flip
# B: 骨干低学习率、身份头高学习率，关闭会破坏相机顺序的水平翻转。
run_variant differential_lr_no_flip \
  "$MANIFEST" \
  --learning-rate 0.0001 --backbone-learning-rate 0.00001 \
  --no-horizontal-flip --label-smoothing 0.1
# C: 更保守骨干更新，检验过拟合是否由骨干漂移造成。
run_variant differential_lr_very_low \
  "$MANIFEST" \
  --learning-rate 0.00005 --backbone-learning-rate 0.000003 \
  --no-horizontal-flip --label-smoothing 0.1

# 只有人工50cm valid上的正式三组修复仍低于论文门槛时，才启用明确标记为
# 作者预测伪标签的独立弱监督消融。20cm外部评价数据没有参与数据生成或选模。
formal_best="$("$PYTHON" - "$OUTPUT_ROOT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
names = ("frozen_backbone", "differential_lr_no_flip", "differential_lr_very_low")
values = []
for name in names:
    report = json.loads(
        (root / name / "evaluation" / "evaluation_summary.json").read_text(
            encoding="utf-8"
        )
    )
    values.append(float(report["macro_top1_accuracy"]))
print(max(values))
PY
)" || exit $?
printf 'reid_formal_repair_best_macro_top1=%s gate=%s\n' "$formal_best" "$PAPER_GATE"
needs_pseudolabel="$("$PYTHON" - "$formal_best" "$PAPER_GATE" <<'PY'
import sys
print("1" if float(sys.argv[1]) < float(sys.argv[2]) else "0")
PY
)" || exit $?
if [[ "$needs_pseudolabel" == "1" ]]; then
  for pair in \
    "margin20=$PSEUDO_MARGIN20_ROOT" \
    "margin1=$PSEUDO_MARGIN1_ROOT"; do
    name="${pair%%=*}"
    root="${pair#*=}"
    status="$DATA_ROOT/logs/reid_social_pseudolabel_${name}_assembled_20260720.status"
    if [[ ! -s "$status" || "$(tr -d '[:space:]' < "$status")" != "0" \
          || ! -s "$root/manifest.csv" \
          || ! -s "$root/validation/validation_summary.json" ]]; then
      printf 'reid_pseudolabel_dataset_not_accepted name=%s root=%s status=%s\n' \
        "$name" "$root" "$status"
      exit 3
    fi
  done
  "$PYTHON" - "$PSEUDO_MARGIN20_ROOT" "$PSEUDO_MARGIN1_ROOT" \
    "$OUTPUT_ROOT/pseudolabel_training_provenance.json" <<'PY'
import hashlib
import json
import os
import sys
from pathlib import Path

def fingerprint(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "size_bytes": path.stat().st_size,
            "sha256": digest.hexdigest()}

records = []
for root_text in sys.argv[1:3]:
    root = Path(root_text)
    validation_path = root / "validation" / "validation_summary.json"
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if not (validation.get("success") is True
            and validation.get("manual_ground_truth") is False
            and validation.get("external_20cm_used") is False):
        raise RuntimeError(f"Invalid ReID pseudolabel validation: {validation_path}")
    records.append({"root": str(root), "manifest": fingerprint(root / "manifest.csv"),
                    "validation": fingerprint(validation_path),
                    "pseudolabel_count": validation["pseudolabel_count"]})
output = Path(sys.argv[3])
payload = {"success": True, "label_semantics": "author_prediction_pseudolabel_not_gt",
           "selection_split": "manual_50cm_temporal_valid",
           "external_20cm_used": False, "records": records}
temporary = output.with_suffix(".json.tmp")
temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
os.replace(temporary, output)
PY
  run_variant pseudolabel_margin20 "$PSEUDO_MARGIN20_ROOT/manifest.csv" \
    --learning-rate 0.0001 --backbone-learning-rate 0.00001 \
    --no-horizontal-flip --label-smoothing 0.1
  run_variant pseudolabel_margin1 "$PSEUDO_MARGIN1_ROOT/manifest.csv" \
    --learning-rate 0.0001 --backbone-learning-rate 0.00001 \
    --no-horizontal-flip --label-smoothing 0.1
else
  printf 'reid_pseudolabel_ablation_skipped=formal_repair_reached_gate\n'
fi

"$PYTHON" - "$OUTPUT_ROOT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for path in sorted(root.glob("*/evaluation/evaluation_summary.json")):
    data = json.loads(path.read_text())
    rows.append(
        {
            "variant": path.parent.parent.name,
            "top1": data.get("top1_accuracy"),
            "top3": data.get("top3_accuracy"),
        }
    )
(root / "repair_ablation_summary.json").write_text(
    json.dumps(rows, indent=2), encoding="utf-8"
)
print(json.dumps(rows, indent=2))
PY
printf 'reid_repair_finished=%s\n' "$(date --iso-8601=seconds)"
