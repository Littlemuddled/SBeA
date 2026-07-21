#!/usr/bin/env bash
set -uo pipefail

# 把教师一致特征蒸馏候选接入原valid-only选择器；外部20cm仍只在选择完成后评价一次。
DATA_ROOT="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
export SBEA_REID_EXTRA_STATUS="$DATA_ROOT/logs/reid_feature_distillation_repair_20260720.status"
export SBEA_REID_EXTRA_PID_FILE="$DATA_ROOT/logs/reid_feature_distillation_repair_20260720.pid"
export SBEA_REID_EXTRA_VARIANT_NAME="teacher_consistent_feature_distillation"
export SBEA_REID_EXTRA_VARIANT_ROOT="$DATA_ROOT/outputs/experiments/reid_feature_distillation_repair_20260720"
export SBEA_REID_FINAL_OUTPUT_ROOT="$DATA_ROOT/outputs/experiments/reid_feature_repair_final_20260720"
export SBEA_REID_FINAL_STATUS="$DATA_ROOT/logs/reid_feature_repair_finalize_20260720.status"
export SBEA_REID_FINAL_LOG="$DATA_ROOT/logs/reid_feature_repair_finalize_20260720.log"
export SBEA_REID_FINAL_PID_FILE="$DATA_ROOT/logs/reid_feature_repair_finalize_20260720.pid"
export SBEA_REID_CROSS_MANIFEST="$DATA_ROOT/data/official_full/prepared/reid_protocols/20cm_external_test_rebuilt_20260720/manifest.csv"
export SBEA_REID_CROSS_SPLIT="test"
export SBEA_REID_CROSS_DATASET_SUMMARY="$DATA_ROOT/data/official_full/prepared/reid_protocols/20cm_external_test_rebuilt_20260720/dataset_summary.json"

exec bash scripts/run_reid_repair_finalize.sh
