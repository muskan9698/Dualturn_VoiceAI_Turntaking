"""
Evaluate our model variants (A-G) on Table 1: 5-class agent actions + anticipation.

Reuses core functions from evaluation/agent_action_eval.py.
Loops over all available checkpoints, produces per-model results + summary table.

Usage:
  cd <repo_root>
  python -u evaluation/eval_table1.py [--device cuda]
  python -u evaluation/eval_table1.py --models B D [--device cuda]
"""

import argparse
import json
import numpy as np
from pathlib import Path
from collections import Counter

REPO_ROOT = Path(__file__).resolve().parent.parent

from evaluation.agent_action_eval import (
    load_model, process_sessions,
    fit_5class, evaluate_5class,
    fit_anticipation, evaluate_anticipation,
    CLASS_NAMES, FEAT_SUBSETS, MS_PER_FRAME,
    get_data_paths,
)

OUTPUT_DIR = REPO_ROOT / "results" / "table1"

MODEL_REGISTRY = {
    "A": {
        "name": "A -- LoRA (main)",
        "checkpoint": "checkpoints/stage2/model_A/best.pt",
    },
    "B": {
        "name": "B -- LoRA + CB",
        "checkpoint": "checkpoints/stage2/model_B/best.pt",
    },
    "C": {
        "name": "C -- No Pretrain",
        "checkpoint": "checkpoints/stage2/model_C/best.pt",
    },
    "D": {
        "name": "D -- LSTM",
        "checkpoint": "checkpoints/stage2/model_D/best.pt",
    },
    "E": {
        "name": "E -- Full FT",
        "checkpoint": "checkpoints/stage2/model_E/best.pt",
    },
    "F": {
        "name": "F -- Discrete",
        "checkpoint": "checkpoints/stage2/model_F/best.pt",
    },
    "G": {
        "name": "G -- Text-Aware PT",
        "checkpoint": "checkpoints/stage2/model_G/best.pt",
    },
}


def compute_wf1_4(y_true, y_pred):
    """Weighted F1 over first 4 classes only (exclude BC=4)."""
    from sklearn.metrics import f1_score
    mask = y_true < 4
    if mask.sum() == 0:
        return float("nan")
    return float(f1_score(y_true[mask], y_pred[mask],
                          average="weighted", zero_division=0))


def extract_table1_row(results_5class, results_antic, X_test, y_test,
                       fitted_5class, subset_name="LR-all"):
    """Extract the specific metrics needed for Table 1."""
    subset_res = results_5class[subset_name]

    fit = fitted_5class[subset_name]
    X_sub = X_test[:, fit["feat_idx"]]
    X_scaled = fit["scaler"].transform(X_sub)
    y_pred = fit["lr"].predict(X_scaled)
    wf1_4 = compute_wf1_4(y_test, y_pred)

    offsets_ms = results_antic["offsets_ms"]
    antic_auc = results_antic[subset_name]["auc"]

    def auc_at_offset(target_ms):
        for i, ms in enumerate(offsets_ms):
            if abs(ms - target_ms) < 1:
                return antic_auc[i]
        return float("nan")

    return {
        "ST_AUC": subset_res["per_class_auc"].get("start-talking", float("nan")),
        "CL_AUC": subset_res["per_class_auc"].get("continue-listening", float("nan")),
        "SL_AUC": subset_res["per_class_auc"].get("start-listening", float("nan")),
        "CT_AUC": subset_res["per_class_auc"].get("continue-talking", float("nan")),
        "BC_AUC": subset_res["per_class_auc"].get("backchannel", float("nan")),
        "wF1_4": wf1_4,
        "wF1_5": subset_res["weighted_f1"],
        "Ant_240": auc_at_offset(-240.0),
        "Ant_400": auc_at_offset(-400.0),
    }


def evaluate_model(model_id, model_info, device, max_val=None, dataset="swb",
                   data_dir_override=None, checkpoint_override=None):
    """Run full evaluation for one model."""
    ckpt_path = Path(checkpoint_override) if checkpoint_override else REPO_ROOT / model_info["checkpoint"]
    if not ckpt_path.exists():
        print(f"\n  [{model_id}] Checkpoint not found: {ckpt_path}")
        return None

    data_dir, splits_path = get_data_paths(dataset, data_dir=data_dir_override)
    ds_label = "Switchboard" if dataset == "swb" else "otoSpeech"

    note = model_info.get("note", "")
    print("\n" + "=" * 70)
    print(f"  {model_info['name']} ({ds_label})")
    if note:
        print(f"  NOTE: {note}")
    print("=" * 70)

    model, input_mode = load_model(str(ckpt_path), device)
    print(f"  input_mode={input_mode}")

    with open(splits_path) as f:
        splits_data = json.load(f)
    val_ids = sorted(s for s, sp in splits_data["splits"].items() if sp == "val")
    test_ids = sorted(s for s, sp in splits_data["splits"].items() if sp == "test")
    if max_val:
        val_ids = val_ids[:max_val]

    print(f"  Dataset: {ds_label}")
    print(f"  Val: {len(val_ids)} sessions, Test: {len(test_ids)} sessions")

    print("\n  Processing val...")
    X_val, y_val, antic_val = process_sessions(
        model, input_mode, val_ids, device, f"{model_id}-val",
        data_dir=data_dir)
    print(f"  Val: {len(y_val)} events, {len(antic_val)} antic events")

    print("\n  Fitting LR on val...")
    fitted_5class = fit_5class(X_val, y_val)
    fitted_antic = fit_anticipation(antic_val)

    print("\n  Processing test...")
    X_test, y_test, antic_test = process_sessions(
        model, input_mode, test_ids, device, f"{model_id}-test",
        data_dir=data_dir)
    print(f"  Test: {len(y_test)} events, {len(antic_test)} antic events")

    print("\n  Evaluating on test...")
    results_5class = evaluate_5class(X_test, y_test, fitted_5class)
    results_antic = evaluate_anticipation(antic_test, fitted_antic)

    row = extract_table1_row(results_5class, results_antic,
                             X_test, y_test, fitted_5class, "LR-all")
    row_core8 = extract_table1_row(results_5class, results_antic,
                                   X_test, y_test, fitted_5class, "Core-8")

    del model
    import torch
    torch.cuda.empty_cache()

    def make_serializable(obj):
        if isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [make_serializable(x) for x in obj]
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    full_results = {
        "model_id": model_id,
        "model_name": model_info["name"],
        "checkpoint": model_info["checkpoint"],
        "table1_row": row,
        "table1_row_core8": row_core8,
        "part_a_5class": make_serializable(results_5class),
        "part_b_anticipation": make_serializable(results_antic),
        "class_names": CLASS_NAMES,
        "feature_subsets": {k: list(v) for k, v in FEAT_SUBSETS.items()},
        "test_distribution": dict(Counter(int(x) for x in y_test)),
    }

    return row, row_core8, full_results


def print_summary_table(all_rows, dataset="swb"):
    ds_label = "Switchboard" if dataset == "swb" else "otoSpeech"
    print("\n\n" + "=" * 90)
    print(f"  TABLE 1 SUMMARY - Agent Actions ({ds_label} test)")
    print("=" * 90)
    header = f"  {'Model':<22s}"
    for col in ["ST", "CL", "SL", "CT", "BC", "wF1-4", "wF1-5", "A@240", "A@400"]:
        header += f"  {col:>6s}"
    print(header)
    print("  " + "-" * 22 + ("  " + "-" * 6) * 9)

    for model_id in sorted(all_rows.keys()):
        row = all_rows[model_id]
        name = MODEL_REGISTRY[model_id]["name"][:22]

        def fmt(v):
            if isinstance(v, float) and np.isnan(v):
                return "  -  "
            return f"{v:.3f}"

        line = f"  {name:<22s}"
        for k in ["ST_AUC", "CL_AUC", "SL_AUC", "CT_AUC", "BC_AUC",
                   "wF1_4", "wF1_5", "Ant_240", "Ant_400"]:
            line += f"  {fmt(row[k]):>6s}"
        print(line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dataset", default="swb", choices=["swb", "oto"],
                        help="Dataset: swb (Switchboard) or oto (otoSpeech)")
    parser.add_argument("--models", nargs="*", default=None,
                        help="Model IDs to evaluate (e.g. B C D). Default: all available.")
    parser.add_argument("--max-val", type=int, default=None,
                        help="Limit val sessions (for quick testing)")
    parser.add_argument("--data-dir", default=None,
                        help="Path to data directory (default: <repo_root>/data)")
    parser.add_argument("--checkpoint", default=None,
                        help="Override checkpoint path for the selected model (absolute path)")
    args = parser.parse_args()

    ds_label = "Switchboard" if args.dataset == "swb" else "otoSpeech"
    result_suffix = f"_{args.dataset}" if args.dataset != "swb" else ""

    if args.models:
        model_ids = [m.upper() for m in args.models]
    else:
        model_ids = list(MODEL_REGISTRY.keys())

    available = []
    for mid in model_ids:
        if mid not in MODEL_REGISTRY:
            print(f"  Unknown model ID: {mid}")
            continue
        ckpt = Path(args.checkpoint) if (args.checkpoint and len(model_ids) == 1) else REPO_ROOT / MODEL_REGISTRY[mid]["checkpoint"]
        if ckpt.exists():
            available.append(mid)
        else:
            print(f"  [{mid}] Checkpoint not found, skipping: {ckpt}")

    print(f"\n  Dataset: {ds_label}")
    print(f"  Models to evaluate: {available}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = {}
    all_rows_core8 = {}
    all_results = {}

    for mid in available:
        result = evaluate_model(mid, MODEL_REGISTRY[mid], args.device,
                                args.max_val, dataset=args.dataset,
                                data_dir_override=args.data_dir,
                                checkpoint_override=args.checkpoint)
        if result is None:
            continue
        row, row_core8, full = result
        all_rows[mid] = row
        all_rows_core8[mid] = row_core8
        all_results[mid] = full

        model_dir = OUTPUT_DIR / mid
        model_dir.mkdir(parents=True, exist_ok=True)
        out_name = f"results{result_suffix}.json"
        with open(model_dir / out_name, "w") as f:
            json.dump(full, f, indent=2)
        print(f"\n  Saved {mid} -> {model_dir}/{out_name}")

        print(f"\n  [{mid}] Table 1 row (LR-all, 16 feats):")
        for k, v in row.items():
            if isinstance(v, float) and np.isnan(v):
                print(f"    {k}: N/A")
            else:
                print(f"    {k}: {v:.4f}")

        print(f"\n  [{mid}] Table 1 row (Core-8, 8 feats):")
        for k, v in row_core8.items():
            if isinstance(v, float) and np.isnan(v):
                print(f"    {k}: N/A")
            else:
                print(f"    {k}: {v:.4f}")

    if all_rows:
        print(f"\n\n{'=' * 90}")
        print(f"  LR-all (16 signals)")
        print(f"{'=' * 90}")
        print_summary_table(all_rows, dataset=args.dataset)

        print(f"\n\n{'=' * 90}")
        print(f"  Core-8 (EOT, HOLD, BOT, BC only)")
        print(f"{'=' * 90}")
        print_summary_table(all_rows_core8, dataset=args.dataset)

        combined_name = f"table1_combined{result_suffix}.json"
        combined_path = OUTPUT_DIR / combined_name
        with open(combined_path, "w") as f:
            json.dump(
                {mid: {"LR-all": r["table1_row"], "Core-8": r["table1_row_core8"]}
                 for mid, r in all_results.items()},
                f, indent=2)
        print(f"\n  Combined table -> {combined_path}")


if __name__ == "__main__":
    main()
