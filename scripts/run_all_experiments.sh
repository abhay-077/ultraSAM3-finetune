#!/usr/bin/env bash
# Run all 6 required UltraSAM3 fine-tuning experiments (3 datasets x {no-aug, with-aug}, 35 epochs each = 210 epochs total).
# Usage:
#   bash scripts/run_all_experiments.sh
# Optional overrides:
#   BATCH_SIZE=4 GRAD_ACCUM=2 bash scripts/run_all_experiments.sh

set -euo pipefail

BATCH_SIZE="${BATCH_SIZE:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
EPOCHS="${EPOCHS:-35}"

CONFIGS=(
  "configs/bus_bra_no_aug.yaml"
  "configs/bus_bra_with_aug.yaml"
  "configs/mmotu_no_aug.yaml"
  "configs/mmotu_with_aug.yaml"
  "configs/tn3k_no_aug.yaml"
  "configs/tn3k_with_aug.yaml"
)

echo "=== Running 6 UltraSAM3 Fine-Tuning Experiments (${EPOCHS} epochs each) ==="
echo "    batch_size=${BATCH_SIZE}, grad_accum_steps=${GRAD_ACCUM}"

for cfg in "${CONFIGS[@]}"; do
  echo ""
  echo ">>> Starting: ${cfg}"
  python train.py \
    --config "${cfg}" \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE}" \
    --grad-accum-steps "${GRAD_ACCUM}"
done

echo ""
echo "=== All 6 experiments completed. Re-running unified evaluation table ==="
python eval.py --all --split test --batch-size "${BATCH_SIZE}"
