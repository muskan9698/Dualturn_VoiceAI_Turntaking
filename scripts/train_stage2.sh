#!/bin/bash
# DualTurn: Stage-2 Turn-Taking Signal Prediction
#
# Trains all paper model variants (A-G).
# Each model uses a different config with specific ablation settings.
#
# Usage:
#   bash scripts/train_stage2.sh              # Train all models A-G
#   bash scripts/train_stage2.sh A E          # Train only models A and E
#
# Prerequisites:
#   - Stage-1 checkpoints (for models A, B, E, F, G)
#   - Processed data in data/otospeech_processed/ and data/switchboard_processed/

set -euo pipefail

ALL_MODELS="A B C D E F G"
MODELS="${@:-$ALL_MODELS}"

echo "=============================================="
echo "DualTurn Stage-2: Turn-Taking Signal Prediction"
echo "=============================================="
echo "Models to train: ${MODELS}"

for MODEL in $MODELS; do
    CONFIG="configs/stage2/model_${MODEL}.yaml"
    if [ ! -f "$CONFIG" ]; then
        echo "[WARNING] Config not found: ${CONFIG}, skipping model ${MODEL}"
        continue
    fi
    echo ""
    echo "----------------------------------------------"
    echo "Training Model ${MODEL}..."
    echo "  Config: ${CONFIG}"
    echo "----------------------------------------------"
    python train.py --config "$CONFIG"
    echo "Model ${MODEL} training complete."
done

echo ""
echo "=============================================="
echo "Stage-2 training complete!"
echo "=============================================="
echo ""
echo "Checkpoints saved in checkpoints/stage2/model_*/best.pt"
echo "Next: Evaluate with 'bash scripts/eval_all.sh'"
