#!/usr/bin/env bash
set -euo pipefail

MEL_DIR="${MEL_DIR:-vocoder_mel_exports/fp32_mfa_pe_100batches}"
MEL_KEY="${MEL_KEY:-mel_pred}"
CHECKPOINT="${CHECKPOINT:-hifigan_binary_tws_kd/hifigan_binary_tws_kd_best_dequant.pth.tar}"
MAX_CALIB="${MAX_CALIB:-100}"
MAX_EVAL="${MAX_EVAL:-50}"
OUT_ROOT="${OUT_ROOT:-/tmp/worke/hifigan_activation_quant_quality}"

mkdir -p "${OUT_ROOT}/calibration" "${OUT_ROOT}/metrics" "${OUT_ROOT}/wavs"

for MODE in int8 int4 ternary binary; do
  echo "================================================================================"
  echo "[CALIBRATE] ${MODE}"
  python calibrate_hifigan_real_activations.py \
    --mel_dir "${MEL_DIR}" \
    --mel_key "${MEL_KEY}" \
    --checkpoint "${CHECKPOINT}" \
    --mode "${MODE}" \
    --max_files "${MAX_CALIB}" \
    --kinds conv1d \
    --include resblocks \
    --out_json "${OUT_ROOT}/calibration/hifigan_${MODE}_activation_scales.json"

  echo "================================================================================"
  echo "[EVALUATE] ${MODE}"
  python evaluate_hifigan_real_activations.py \
    --mel_dir "${MEL_DIR}" \
    --mel_key "${MEL_KEY}" \
    --checkpoint "${CHECKPOINT}" \
    --activation_scales "${OUT_ROOT}/calibration/hifigan_${MODE}_activation_scales.json" \
    --max_files "${MAX_EVAL}" \
    --kinds conv1d \
    --include resblocks \
    --method_name "binary_tws_kd_${MODE}_act" \
    --out_dir "${OUT_ROOT}/wavs" \
    --out_json "${OUT_ROOT}/metrics/hifigan_binary_tws_kd_${MODE}_act_quality.json" \
    --out_csv "${OUT_ROOT}/metrics/hifigan_binary_tws_kd_${MODE}_act_quality.csv"
done

echo "[DONE] Results saved under ${OUT_ROOT}"
