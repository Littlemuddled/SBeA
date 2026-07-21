#!/usr/bin/env bash
set -uo pipefail

# 通用COCA-VisTR正式实验。调用方必须先完成GPU排队，并显式传入数据根和选择报告。
REPO_ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PYTHON="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
COCA_ROOT="${SBEA_VISTR_COCA_DATASET_ROOT:?missing SBEA_VISTR_COCA_DATASET_ROOT}"
RUN_TAG="${SBEA_VISTR_COCA_RUN_TAG:?missing SBEA_VISTR_COCA_RUN_TAG}"
DATA_SELECTION_REPORT="${SBEA_VISTR_COCA_SELECTION_REPORT:?missing selection report}"
AUTHOR_DATASET="$DATA_ROOT/data/official_full/extracted/SM_fig1_data/SBM-VIS-VIStR-12"
ARCHITECTURE="$DATA_ROOT/models/official/fig2/vistr/checkpoint0014.pth"
COCO_PRIMARY="$DATA_ROOT/models/backbones/384_coco_r101.pth"
COCO_RECOVERED="$DATA_ROOT/models/backbones/recovered_20260720/384_coco_r101.pth"
if [[ -n "${SBEA_VISTR_COCA_COCO_PRETRAINED:-}" ]]; then
  COCO_PRETRAINED="$SBEA_VISTR_COCA_COCO_PRETRAINED"
elif [[ -r "$COCO_PRIMARY" ]]; then
  COCO_PRETRAINED="$COCO_PRIMARY"
else
  # NAS root-squash会让mode=000文件可以stat但无法读取；保留原文件不动，使用同哈希副本。
  COCO_PRETRAINED="$COCO_RECOVERED"
fi
OUTPUT_ROOT="$DATA_ROOT/outputs/experiments/vistr_python_coca_$RUN_TAG"
TRAIN_ROOT="$OUTPUT_ROOT/training"
SELECTION_ROOT="$OUTPUT_ROOT/checkpoint_selection"
EXTERNAL_ROOT="$OUTPUT_ROOT/external_official_test"
MONITOR_ROOT="$OUTPUT_ROOT/monitoring"
MONITOR_STOP="$MONITOR_ROOT/resource_monitor.stop"
MONITOR_PID=""
LOG="$DATA_ROOT/logs/vistr_python_coca_$RUN_TAG.log"
STATUS="$DATA_ROOT/logs/vistr_python_coca_$RUN_TAG.status"
PID_FILE="$DATA_ROOT/logs/vistr_python_coca_$RUN_TAG.pid"

finish() {
  local shell_status=$?
  local final_status="$shell_status"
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
        --output-dir "$MONITOR_ROOT" >> "$LOG" 2>&1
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

cd "$REPO_ROOT"
mkdir -p "$TRAIN_ROOT" "$SELECTION_ROOT" "$EXTERNAL_ROOT" "$MONITOR_ROOT" \
  "$(dirname "$STATUS")"
rm -f "$STATUS"
printf '%s\n' "$$" > "$PID_FILE"
printf 'vistr_coca_experiment_started=%s dataset=%s selection=%s\n' \
  "$(date --iso-8601=seconds)" "$COCA_ROOT" "$DATA_SELECTION_REPORT" >> "$LOG"
printf 'vistr_coca_coco_pretrained=%s\n' "$COCO_PRETRAINED" >> "$LOG"

for required in "$COCA_ROOT" "$DATA_SELECTION_REPORT" "$ARCHITECTURE" "$COCO_PRETRAINED"; do
  if [[ ! -r "$required" ]]; then
    printf 'missing_or_unreadable_vistr_coca_input=%s\n' "$required" >> "$LOG"
    exit 3
  fi
done
coco_digest="$(sha256sum "$COCO_PRETRAINED" | awk '{print $1}')"
architecture_digest="$(sha256sum "$ARCHITECTURE" | awk '{print $1}')"
if [[ "$coco_digest" != "1091c790222f6e3687c30853aa8fda540c9693d3837fc52c2d9c09d57e48265c" ]]; then
  printf 'vistr_coca_coco_sha256_mismatch=%s\n' "$coco_digest" >> "$LOG"
  exit 3
fi
if [[ "$architecture_digest" != "7eb2ef175f2093dd0c4268c998e7cebcd77df57d2cce0e32f141578f430325c7" ]]; then
  printf 'vistr_coca_architecture_sha256_mismatch=%s\n' "$architecture_digest" >> "$LOG"
  exit 3
fi

# 选择报告必须只使用train，并且selected_dataset_root与调用方传入路径完全一致。
"$PYTHON" - "$DATA_SELECTION_REPORT" "$COCA_ROOT" <<'PY' >> "$LOG" 2>&1
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
expected = Path(sys.argv[2]).resolve()
actual = Path(report.get("selected_dataset_root", "")).resolve()
ok = (
    report.get("success") is True
    and report.get("selection_split") == "train"
    and report.get("valid_used_for_selection") is False
    and report.get("test_used_for_selection") is False
    and actual == expected
)
if not ok:
    raise RuntimeError(
        f"Invalid COCA selection provenance: expected={expected} actual={actual}"
    )
PY
provenance_code=$?
if [[ "$provenance_code" != "0" ]]; then
  exit "$provenance_code"
fi

# 训练前重新执行全部JPEG/RLE/NPZ/背景验收，防止等待期间数据被修改。
"$PYTHON" scripts/validate_public_coca_full.py \
  --dataset-root "$COCA_ROOT" --author-dataset-root "$AUTHOR_DATASET" \
  >> "$LOG" 2>&1 || exit $?

rm -f "$MONITOR_STOP" "$MONITOR_ROOT/resource_monitor.status"
"$PYTHON" scripts/monitor_resources.py \
  --output-csv "$MONITOR_ROOT/resource_samples.csv" \
  --project-root "$OUTPUT_ROOT" --stop-file "$MONITOR_STOP" \
  --completion-status "$MONITOR_ROOT/resource_monitor.status" \
  --interval-seconds 10 >> "$LOG" 2>&1 &
MONITOR_PID=$!

training_complete=1
if [[ -s "$TRAIN_ROOT/training_summary.json" ]]; then
  "$PYTHON" - "$TRAIN_ROOT/training_summary.json" "$COCA_ROOT" <<'PY'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
provenance = summary.get("training_provenance", {})
complete = (
    summary.get("success") is True
    and Path(summary.get("dataset_root", "")).resolve() == Path(sys.argv[2]).resolve()
    and summary.get("epochs_requested") == 30
    and summary.get("dataset_samples") == 33051
    and len(summary.get("history", [])) == 30
    and provenance.get("root_initialization_mode")
    == "official_coco_pretrained_sbea_heads_reset"
    and provenance.get("coco_initialization", {}).get("exact_loaded_tensor_count") == 738
)
raise SystemExit(0 if complete else 1)
PY
  training_complete=$?
fi

if [[ "$training_complete" != "0" ]]; then
  mode=(
    --coco-pretrained-checkpoint "$COCO_PRETRAINED"
    --architecture-checkpoint "$ARCHITECTURE"
  )
  if [[ -s "$TRAIN_ROOT/checkpoint.pth" ]]; then
    mode=(--resume-checkpoint "$TRAIN_ROOT/checkpoint.pth")
    printf 'vistr_coca_resume_checkpoint=%s\n' "$TRAIN_ROOT/checkpoint.pth" >> "$LOG"
  fi
  /usr/bin/time -v "$PYTHON" scripts/train_vistr.py \
    --repo "$REPO_ROOT" --dataset-root "$COCA_ROOT" --output-dir "$TRAIN_ROOT" \
    --device cuda:0 --epochs 30 --batch-size 1 --workers 8 \
    --learning-rate 0.0001 --backbone-learning-rate 0.00001 \
    --random-seed 42 "${mode[@]}" >> "$TRAIN_ROOT/training.log" 2>&1
  train_code=$?
  if [[ "$train_code" != "0" ]]; then
    printf 'vistr_coca_training_failed=%s\n' "$train_code" >> "$LOG"
    exit "$train_code"
  fi
fi

# 新COCA valid只用于epoch选择，不请求任何test评价。
"$PYTHON" scripts/select_vistr_checkpoint.py \
  --repo "$REPO_ROOT" --checkpoint-dir "$TRAIN_ROOT" \
  --author-checkpoint "$ARCHITECTURE" --dataset-root "$COCA_ROOT" \
  --output-root "$SELECTION_ROOT" --device cuda:0 \
  --minimum-reference-fraction 1.0 \
  --maximum-area-median-relative-deviation 0.2 >> "$LOG" 2>&1
selection_code=$?
if [[ "$selection_code" != "0" ]]; then
  printf 'vistr_coca_valid_gate_failed=%s\n' "$selection_code" >> "$LOG"
  exit "$selection_code"
fi

# 模型和epoch冻结后，作者公开test才各运行一次候选/作者对照。
"$PYTHON" scripts/evaluate_vistr_dataset.py \
  --repo "$REPO_ROOT" --checkpoint "$SELECTION_ROOT/selected_checkpoint.pth" \
  --dataset-root "$AUTHOR_DATASET" --split test \
  --output-root "$EXTERNAL_ROOT/candidate" --device cuda:0 \
  >> "$EXTERNAL_ROOT/candidate.log" 2>&1 || exit $?
"$PYTHON" scripts/evaluate_vistr_dataset.py \
  --repo "$REPO_ROOT" --checkpoint "$ARCHITECTURE" \
  --dataset-root "$AUTHOR_DATASET" --split test \
  --output-root "$EXTERNAL_ROOT/author" --device cuda:0 \
  >> "$EXTERNAL_ROOT/author.log" 2>&1 || exit $?
"$PYTHON" scripts/compare_vistr_external_test.py \
  --candidate-summary "$EXTERNAL_ROOT/candidate/evaluation_summary.json" \
  --author-summary "$EXTERNAL_ROOT/author/evaluation_summary.json" \
  --selection-report "$SELECTION_ROOT/selection_report.json" \
  --output-root "$EXTERNAL_ROOT/quality_gate" \
  --minimum-reference-fraction 1.0 \
  --maximum-area-median-relative-deviation 0.2 >> "$LOG" 2>&1
quality_code=$?
printf 'vistr_coca_experiment_finished=%s status=%s\n' \
  "$(date --iso-8601=seconds)" "$quality_code" >> "$LOG"
exit "$quality_code"
