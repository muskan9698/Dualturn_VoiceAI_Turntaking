#!/bin/bash
# DualTurn: Full data preparation pipeline
#
# Processes both otoSpeech and Switchboard datasets from raw audio
# to trainable format (Mimi codes + VAD + labels + splits).
#
# Prerequisites:
#   - otoSpeech: HuggingFace access to otoearth/otoSpeech-full-duplex-280h
#   - Switchboard: LDC license, audio WAVs in data/switchboard/audio_wav/
#   - GPU recommended for Mimi encoding and VAD
#
# Usage:
#   bash scripts/prepare_data.sh [--skip-download]

set -euo pipefail

SKIP_DOWNLOAD=false
for arg in "$@"; do
    if [ "$arg" = "--skip-download" ]; then
        SKIP_DOWNLOAD=true
    fi
done

echo "=============================================="
echo "DualTurn Data Preparation Pipeline"
echo "=============================================="

# Step 1: Download otoSpeech
if [ "$SKIP_DOWNLOAD" = false ]; then
    echo ""
    echo "[Step 1/6] Downloading otoSpeech from HuggingFace..."
    python -m dualturn.data.download_otospeech --output-dir data/otospeech/audio
else
    echo ""
    echo "[Step 1/6] Skipping download (--skip-download flag)"
fi

# Step 2: Enumerate metadata
echo ""
echo "[Step 2/6] Extracting otoSpeech metadata..."
python -m dualturn.data.enumerate_otospeech

# Step 3: Process audio (Mimi encode + Silero VAD)
echo ""
echo "[Step 3/6] Processing audio (Mimi encoding + VAD)..."
echo "  Processing otoSpeech..."
python -m dualturn.data.process_otospeech
echo "  Processing Switchboard..."
python -m dualturn.data.process_switchboard

# Step 4: Extract continuous Mimi encoder features
echo ""
echo "[Step 4/6] Extracting continuous Mimi features..."
python -m dualturn.data.extract_mimi_features --dataset otospeech
python -m dualturn.data.extract_mimi_features --dataset switchboard

# Step 5: Generate labels
echo ""
echo "[Step 5/6] Generating labels..."
echo "  Adding start/end labels..."
python -m dualturn.data.add_start_end_labels data/otospeech_processed_npy
python -m dualturn.data.add_start_end_labels data/switchboard_processed_npy
echo "  Generating context-aware labels (EOT/HOLD/BOT/BC)..."
python -m dualturn.data.relabel_context_aware --dataset both

# Step 6: Create train/val/test splits (otoSpeech + Switchboard)
echo ""
echo "[Step 6/6] Creating data splits..."
python -m dualturn.data.create_splits --dataset both

echo ""
echo "=============================================="
echo "Data preparation complete!"
echo "=============================================="
echo ""
echo "Processed data is in:"
echo "  data/otospeech_processed_npy/"
echo "  data/switchboard_processed_npy/"
echo ""
echo "Splits:"
echo "  data/splits.json                (otoSpeech)"
echo "  data/switchboard_splits.json    (Switchboard)"
echo ""
echo "Next: Train Stage-1 with 'bash scripts/train_stage1.sh'"
echo ""
echo "To (re)publish HuggingFace datasets:"
echo "  python -m dualturn.data.build_hf_dataset --dataset both --out-root /tmp/hf_build --verify"
echo "  # add --push --repo-suffix=-staging  for staging dry-run"
echo "  # add --push --confirm-overwrite     to replace canonical (anyreach-ai/dualturn-{otospeech,switchboard}-turn-taking)"
