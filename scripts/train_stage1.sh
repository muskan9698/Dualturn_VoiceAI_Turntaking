#!/bin/bash
# DualTurn: Stage-1 Generative Speech Pretraining
#
# Two phases:
#   1. LoRA adapters only (lr=3e-4)
#   2. Full fine-tune continuation (lr=1e-5, merges LoRA into base)
#
# For Model G (text-aware), use --text flag.
#
# Usage:
#   bash scripts/train_stage1.sh              # Audio-only (for models A,B,C,E,F)
#   bash scripts/train_stage1.sh --text       # Text-aware (for model G)

set -euo pipefail

MODE="audio"
for arg in "$@"; do
    if [ "$arg" = "--text" ]; then
        MODE="text"
    fi
done

echo "=============================================="
echo "DualTurn Stage-1: Generative Pretraining (${MODE})"
echo "=============================================="

# Phase 1: LoRA pretraining
echo ""
echo "[Phase 1/2] LoRA pretraining..."
python train.py --config configs/stage1/pretrain_${MODE}.yaml

# Phase 2: Full fine-tune continuation
echo ""
echo "[Phase 2/2] Full fine-tune continuation..."
python train.py --config configs/stage1/pretrain_${MODE}_ft.yaml

echo ""
echo "=============================================="
echo "Stage-1 pretraining complete!"
echo "=============================================="
echo ""
echo "Checkpoint: checkpoints/stage1/${MODE}_ft/best.pt"
echo "Next: Train Stage-2 with 'bash scripts/train_stage2.sh'"
