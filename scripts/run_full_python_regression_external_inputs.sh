#!/usr/bin/env bash
set -euo pipefail

ROOT="${SBEA_CODE_ROOT:-/home/wk_workspace/code/SBeA}"
DATA="${SBEA_DATA_ROOT:-/mnt/nas/rat_analyze/SBeA}"
PY="${SBEA_PYTHON:-/home/miniconda3/envs/sbea/bin/python}"
STATUS_PATH="${SBEA_REGRESSION_STATUS:-$DATA/logs/run_full_python_regression_external_inputs_20260717.status}"
trap 'code=$?; printf "%s\n" "$code" > "$STATUS_PATH"' EXIT
export PATH="$(dirname "$PY"):$PATH"
export LD_LIBRARY_PATH="/home/miniconda3/envs/sbea/lib:/home/miniconda3/envs/sbea/lib/python3.9/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
cd "$ROOT"

config_count=0
while IFS= read -r config; do
  "$PY" scripts/run_pipeline.py --config "$config" --device cuda:0 \
    --validate-only --skip-input-existence-check >/dev/null
  config_count=$((config_count + 1))
done < <(find configs -maxdepth 1 -type f -name '*.yaml' | sort)
if [[ "$config_count" -ne 24 ]]; then
  echo "expected 24 YAML configs, found $config_count" >&2
  exit 1
fi
echo "CONFIG_VALIDATION_COUNT=$config_count"

find sbea_linux scripts -type f -name '*.py' -print0 | xargs -0 "$PY" -m py_compile
find scripts -maxdepth 1 -type f -name '*.sh' -print0 | xargs -0 -n1 bash -n

"$PY" scripts/test_identity_correction.py
"$PY" scripts/test_config_validation.py
"$PY" scripts/test_visualization_contract.py
"$PY" scripts/test_coca.py
"$PY" scripts/test_coca_splits.py
"$PY" scripts/test_opencv_calibration.py
"$PY" scripts/test_robust_triangulation.py
"$PY" scripts/test_cross_view_matching.py
"$PY" scripts/test_social_features_multi_animal.py

official_id3d="$DATA/outputs/official_minimal/rec11/reid_linux_official_masks_30s_temporal_viterbi/rec11-A1A2-20220803-model-temporal-id3d.mat"
official_social="$DATA/outputs/regression/unified_rec11_temporal_behavior_30s_k4/stages/social_features/social_features.npz"
selection="$($PY -c "import numpy as np; p=np.load('$official_social'); print(','.join(map(str,p['selection'].astype(int).tolist())))")"
"$PY" scripts/test_official_social_feature_compatibility.py \
  --id3d "$official_id3d" --reference-npz "$official_social" --fps 30 \
  --animal-count 2 --keypoint-count 16 --center-keypoint 12 --scale-keypoint 13 \
  --target-length 25 --speed-smoothing-span 30 --selection "$selection"

"$PY" scripts/test_aca_acceleration.py --device cuda:0
"$PY" scripts/test_preflight_failures.py --config configs/official_rec11_preflight.yaml
"$PY" scripts/test_multiview_sync.py --config configs/official_rec11_sync_check.yaml

recon30="$DATA/outputs/official_minimal/rec11/reconstruction_30s/rec11-A1A2-20220803-reconstruction.npz"
pose30="$DATA/outputs/official_minimal/rec11/dlc_video_30s"
identity30="$DATA/outputs/official_minimal/rec11/reid_linux_official_masks_30s_temporal_viterbi/identity_predictions.npz"
"$PY" scripts/test_quality_report_failures.py \
  --config configs/official_rec11_30s_temporal_quality.yaml \
  --reconstruction-npz "$recon30" --pose-root "$pose30" --identity-npz "$identity30"

alternate_id3d="$DATA/outputs/official_minimal/rec11/reid_linux_official_masks_30s/rec11-A1A2-20220803-model-id3d.mat"
"$PY" scripts/test_behavior_input_fingerprint.py \
  --config configs/official_rec11_30s_temporal_behavior_k4.yaml \
  --alternate-id3d "$alternate_id3d" --device cuda:0

reference9="$DATA/outputs/regression/unified_rec11_9frames_temporal_identity/stages/reconstruction/rec11-A1A2-20220803-9frames-temporal-reconstruction.npz"
"$PY" scripts/validate_matching_mode_regression.py \
  --reference-npz "$reference9" \
  --auto-npz "$DATA/outputs/regression/matching_rec11_9f_auto/rec11-9f-auto-reconstruction.npz" \
  --auto-summary "$DATA/outputs/regression/matching_rec11_9f_auto/rec11-9f-auto-reconstruction-summary.json" \
  --beam-npz "$DATA/outputs/regression/matching_rec11_9f_beam1/rec11-9f-beam1-reconstruction.npz" \
  --beam-summary "$DATA/outputs/regression/matching_rec11_9f_beam1/rec11-9f-beam1-reconstruction-summary.json"

"$PY" scripts/validate_temporal_identity_modes.py \
  --predictions-npz "$identity30" --reconstruction-npz "$recon30" \
  --output "$DATA/outputs/regression/temporal_identity_modes_rec11_30s.json"

beam_root="$DATA/outputs/regression/unified_rec11_9frames_temporal_identity_beam"
"$PY" scripts/validate_temporal_reid_run.py \
  --output-dir "$beam_root/stages/identity" \
  --id3d "$beam_root/stages/identity/rec11-A1A2-20220803-9frames-temporal-beam-model-id3d.mat" \
  --baseline-npz "$DATA/outputs/regression/unified_rec11_9frames_temporal_identity/stages/identity/identity_predictions.npz" \
  --expected-frames 9 --expected-keypoints 16 --require-baseline-corrected-equal \
  --output "$beam_root/temporal_beam_validation.json"

external_recon="$DATA/outputs/regression/unified_rec11_9frames_external_pose_reconstruction/stages/reconstruction"
external_identity="$DATA/outputs/regression/unified_rec11_9frames_external_identity_inputs/stages/identity"
external_pose="$DATA/outputs/regression/unified_rec11_9frames_temporal_identity/stages/pose2d"
external_seg="$DATA/outputs/regression/unified_rec11_9frames_temporal_identity/stages/segmentation"
"$PY" scripts/validate_external_inputs_run.py \
  --reconstruction-dir "$external_recon" \
  --reconstruction-stem rec11-A1A2-20220803-9frames-external-pose \
  --identity-dir "$external_identity" \
  --identity-id3d "$external_identity/rec11-A1A2-20220803-9frames-external-identity-model-id3d.mat" \
  --reference-reconstruction "$reference9" \
  --reference-identity "$DATA/outputs/regression/unified_rec11_9frames_temporal_identity/stages/identity/identity_predictions.npz" \
  --expected-pose-root "$external_pose" --expected-segmentation-root "$external_seg" \
  --output "$DATA/outputs/regression/external_inputs_validation.json"

"$PY" scripts/test_external_input_fingerprint.py \
  --config configs/official_rec11_9frames_external_pose_reconstruction.yaml \
  --field pose_root \
  --alternate "$DATA/outputs/regression/unified_rec11_9frames_beam_matching/stages/pose2d" \
  --stage reconstruction --device cuda:0
"$PY" scripts/test_external_input_content_fingerprint.py \
  --config configs/official_rec11_30s_external_full_python_robust45.yaml \
  --reconstruction-npz "$DATA/outputs/regression/unified_rec11_30s_external_full_python_robust45_continuity/stages/reconstruction/rec11-A1A2-20220803-full-python-robust45-continuity-30s-reconstruction.npz" \
  --device cuda:0

"$PY" scripts/validate_unified_behavior_run.py \
  --output-dir "$DATA/outputs/regression/unified_rec11_temporal_behavior_30s_k4" \
  --expected-frames 900 --expected-l2-clusters 4
"$PY" scripts/validate_synthetic_multiview_run.py \
  --root "$DATA/fixtures/synthetic_3cam_3animal_5kp"

full900="$DATA/outputs/regression/unified_rec11_30s_external_full_python_robust45_continuity"
"$PY" scripts/validate_full_python_run.py \
  --config configs/official_rec11_30s_external_full_python_robust45.yaml \
  --output-dir "$full900" --expected-frames 900 \
  --expected-triangulation-mode robust_subset --expected-device cuda:0 \
  --output "$full900/full_python_validation.json"
"$PY" scripts/validate_unified_behavior_run.py \
  --output-dir "$full900" --expected-frames 900 --expected-l2-clusters 4

visual900="$DATA/outputs/regression/unified_rec11_30s_external_full_python_visual_v1"
"$PY" scripts/validate_full_python_run.py \
  --config configs/official_rec11_30s_external_full_python_visual.yaml \
  --output-dir "$visual900" --expected-frames 900 \
  --expected-triangulation-mode robust_subset --expected-device cuda:0 \
  --output "$visual900/full_validation.json"
"$PY" scripts/validate_visual_outputs.py \
  --output-dir "$visual900" \
  --required-stages preflight,sync_check,segmentation,pose2d,reconstruction,identity,quality_report,social_features,behavior_l1,behavior_l2_init,behavior_l2_aca,behavior_map \
  --output-json "$visual900/visual_validation.json"

# 四类训练冒烟结果也必须经过统一入口的resume检查和独立媒体验收。
"$PY" scripts/run_pipeline.py --config configs/official_yolact_training_smoke.yaml --device cuda:0
"$PY" scripts/run_pipeline.py --config configs/official_rec11_9frames_coca_training.yaml --device cuda:0
"$PY" scripts/run_pipeline.py --config configs/official_reid_training_smoke.yaml --device cuda:0
"$PY" scripts/run_pipeline.py --config configs/official_dlc_training_smoke.yaml --device cuda:0
"$PY" scripts/validate_visual_outputs.py \
  --output-dir "$DATA/outputs/regression/unified_yolact_training_smoke" \
  --required-stages yolact_dataset,yolact_train
"$PY" scripts/validate_visual_outputs.py \
  --output-dir "$DATA/outputs/regression/unified_rec11_9frames_coca_training" \
  --required-stages yolact_pseudo,coca_dataset,vistr_train
"$PY" scripts/validate_visual_outputs.py \
  --output-dir "$DATA/outputs/regression/unified_reid_training_smoke" \
  --required-stages reid_manifest,reid_train
"$PY" scripts/validate_visual_outputs.py \
  --output-dir "$DATA/outputs/regression/unified_dlc_training_step1_smoke" \
  --required-stages dlc_dataset,dlc_train

"$PY" scripts/run_pipeline.py \
  --config configs/official_rec11_9frames_external_pose_reconstruction.yaml --device cuda:0
"$PY" scripts/run_pipeline.py \
  --config configs/official_rec11_9frames_external_identity_inputs.yaml --device cuda:0
"$PY" scripts/run_pipeline.py \
  --config configs/official_rec11_9frames_temporal_identity_beam.yaml --device cuda:0
"$PY" scripts/run_pipeline.py \
  --config configs/official_rec11_9frames_beam_matching.yaml --device cuda:0
"$PY" scripts/run_pipeline.py \
  --config "$DATA/fixtures/synthetic_3cam_3animal_5kp/synthetic_custom.yaml" --device cuda:0
"$PY" scripts/run_pipeline.py \
  --config configs/official_rec11_30s_external_full_python_robust45.yaml --device cuda:0

echo FULL_EXTERNAL_INPUTS_REGRESSION_OK
