"""
Generate anticipation speed-accuracy tradeoff curves (F1 and AUC vs time offset).
Includes VAP baseline and our model's 3 feature subsets.

Reads from results/table1/ and results/vap_baseline/.
Saves output to results/figure2_anticipation.pdf.

Usage:
  cd <repo_root>
  python evaluation/plot_anticipation.py
  python evaluation/plot_anticipation.py --model-id A
"""

import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results" / "table1"
VAP_ANTIC_PATH = REPO_ROOT / "results" / "vap_baseline" / "vap_table1_results_swb.json"
OUTPUT_DIR = REPO_ROOT / "results"

COLORS = {"VAP": "#9E9E9E", "FVAD": "#2196F3", "Obvious": "#FF9800", "LR-all": "#E91E63"}
MARKERS = {"VAP": "D", "FVAD": "s", "Obvious": "^", "LR-all": "o"}


def find_model_results(model_id):
    """Find results JSON for a given model ID."""
    model_dir = RESULTS_DIR / model_id
    for name in ["results.json", "results_swb.json"]:
        path = model_dir / name
        if path.exists():
            return path
    # Try combined file
    combined = RESULTS_DIR / "table1_combined.json"
    if combined.exists():
        return combined
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="A",
                        help="Model ID to plot (default: A)")
    args = parser.parse_args()

    # Load our model results
    results_path = find_model_results(args.model_id)
    if results_path is None:
        print(f"  No results found for model {args.model_id} in {RESULTS_DIR}")
        print(f"  Run eval_table1.py first.")
        return

    with open(results_path) as f:
        data = json.load(f)

    # Handle combined vs individual results file
    if "part_b_anticipation" in data:
        ant = data["part_b_anticipation"]
    elif args.model_id in data:
        # Combined file -- need to load individual model results
        print(f"  Combined file found but needs individual results for anticipation curves.")
        print(f"  Looking for individual model results...")
        individual = RESULTS_DIR / args.model_id / "results.json"
        if not individual.exists():
            individual = RESULTS_DIR / args.model_id / "results_swb.json"
        if not individual.exists():
            print(f"  No individual results found for {args.model_id}")
            return
        with open(individual) as f:
            data = json.load(f)
        ant = data["part_b_anticipation"]
    else:
        print(f"  Could not find anticipation data in {results_path}")
        return

    offsets = np.array(ant["offsets_ms"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)

    # VAP baseline (if available)
    has_vap = False
    if VAP_ANTIC_PATH.exists():
        with open(VAP_ANTIC_PATH) as f:
            vap_data = json.load(f)
        if "anticipation" in vap_data:
            vap_antic = vap_data["anticipation"]
            vap_offsets = np.array(vap_antic["offsets_ms"])
            # Use LR-6 results for VAP
            if "lr6" in vap_antic:
                ax1.plot(vap_offsets, vap_antic["lr6"]["f1"],
                         color=COLORS["VAP"], marker=MARKERS["VAP"],
                         markersize=4, linewidth=1.8, label="VAP (baseline)",
                         alpha=0.7, linestyle="--")
                ax2.plot(vap_offsets, vap_antic["lr6"]["auc"],
                         color=COLORS["VAP"], marker=MARKERS["VAP"],
                         markersize=4, linewidth=1.8, label="VAP (baseline)",
                         alpha=0.7, linestyle="--")
                has_vap = True

    # Our model feature subsets
    for name in ["FVAD", "Obvious", "LR-all"]:
        if name not in ant:
            continue
        f1 = ant[name]["f1"]
        auc = ant[name]["auc"]
        lw = 2.5 if name == "LR-all" else 1.8
        label = f"Ours: {name}"
        ax1.plot(offsets, f1, color=COLORS[name], marker=MARKERS[name],
                 markersize=4, linewidth=lw, label=label, alpha=0.9)
        ax2.plot(offsets, auc, color=COLORS[name], marker=MARKERS[name],
                 markersize=4, linewidth=lw, label=label, alpha=0.9)

    for ax, metric in [(ax1, "F1"), (ax2, "AUC")]:
        ax.axvline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.set_xlabel("Time offset relative to speech offset (ms)", fontsize=10)
        ax.set_ylabel(metric, fontsize=11)
        ax.set_title(f"Anticipation: {metric} vs Latency", fontsize=11, fontweight="bold")
        ax.legend(fontsize=8.5, loc="lower right")
        ax.grid(True, alpha=0.2)
        ax.set_xlim(offsets[0] - 30, offsets[-1] + 30)

    ax1.set_ylim(0.55, 0.95)
    ax2.set_ylim(0.60, 0.98)

    # Annotate key points on LR-all curves (if available)
    if "LR-all" in ant:
        lr_f1 = ant["LR-all"]["f1"]
        lr_auc = ant["LR-all"]["auc"]
        offsets_list = list(ant["offsets_ms"])

        if -400.0 in offsets_list and 0.0 in offsets_list:
            idx_400 = offsets_list.index(-400.0)
            idx_0 = offsets_list.index(0.0)

            if idx_400 < len(lr_f1):
                ax1.annotate(f"F1={lr_f1[idx_400]:.3f}\n@-400ms",
                             xy=(-400, lr_f1[idx_400]),
                             xytext=(-700, lr_f1[idx_400] + 0.05),
                             fontsize=8, color=COLORS["LR-all"],
                             arrowprops=dict(arrowstyle="->",
                                             color=COLORS["LR-all"], lw=1.2))
            if idx_0 < len(lr_f1):
                ax1.annotate(f"F1={lr_f1[idx_0]:.3f}\n@0ms",
                             xy=(0, lr_f1[idx_0]),
                             xytext=(150, lr_f1[idx_0] - 0.03),
                             fontsize=8, color=COLORS["LR-all"],
                             arrowprops=dict(arrowstyle="->",
                                             color=COLORS["LR-all"], lw=1.2))

    plt.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for fmt in ["png", "pdf"]:
        out = OUTPUT_DIR / f"figure2_anticipation.{fmt}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"Saved {out}")

    plt.close()


if __name__ == "__main__":
    main()
