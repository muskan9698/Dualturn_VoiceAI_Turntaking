#!/bin/bash
# DualTurn: Run all paper evaluations
#
# Reproduces Tables 1, 2, 3 and Figure 2 from the paper.
#
# Usage:
#   bash scripts/eval_all.sh                    # All evaluations
#   bash scripts/eval_all.sh --device cuda      # Use GPU
#   bash scripts/eval_all.sh --models A E       # Evaluate specific models

set -euo pipefail

DEVICE="cuda"
MODELS="A B C D E F G"

# Parse arguments
ARGS=()
while [[ $# -gt 0 ]]; do
    case $1 in
        --device)
            DEVICE="$2"
            shift 2
            ;;
        --models)
            shift
            MODELS=""
            while [[ $# -gt 0 ]] && [[ ! "$1" == --* ]]; do
                MODELS="$MODELS $1"
                shift
            done
            ;;
        *)
            ARGS+=("$1")
            shift
            ;;
    esac
done

echo "=============================================="
echo "DualTurn: Paper Evaluation Suite"
echo "=============================================="
echo "Device: ${DEVICE}"
echo "Models: ${MODELS}"

# Table 1: Agent Action Prediction (5-class wF1, BC F1, Ant@-240)
echo ""
echo "----------------------------------------------"
echo "Table 1: Agent Action Prediction"
echo "----------------------------------------------"
python evaluation/eval_table1.py --models $MODELS --device $DEVICE

# Table 2: VAP Protocol Frame-Level (S/H, S/L, S-P, BC-P)
echo ""
echo "----------------------------------------------"
echo "Table 2: VAP Protocol Frame-Level"
echo "----------------------------------------------"
python evaluation/eval_table2.py --models A E --device $DEVICE

# Table 3: Word-Level Turn Prediction (AUC, EER)
echo ""
echo "----------------------------------------------"
echo "Table 3: Word-Level Turn Prediction"
echo "----------------------------------------------"
python evaluation/eval_table3.py --models A --device $DEVICE

# VAP Baseline
echo ""
echo "----------------------------------------------"
echo "VAP Baseline Evaluation"
echo "----------------------------------------------"
python evaluation/eval_vap_baseline.py --device $DEVICE

# Figure 2: Anticipation Plot
echo ""
echo "----------------------------------------------"
echo "Figure 2: Anticipation Plot"
echo "----------------------------------------------"
python evaluation/plot_anticipation.py

echo ""
echo "=============================================="
echo "All evaluations complete!"
echo "=============================================="
echo ""
echo "Results saved in results/"
echo "  results/table1/     -- Table 1 results"
echo "  results/table2/     -- Table 2 results"
echo "  results/table3/     -- Table 3 results"
echo "  results/vap_baseline/ -- VAP baseline"
echo "  results/figure2_anticipation.pdf -- Figure 2"
