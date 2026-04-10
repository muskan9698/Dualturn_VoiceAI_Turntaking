"""
Table 2: External Comparison -- Frame-Level (Switchboard, VAP Protocol)

Evaluate our best model on VAP's 4 zero-shot tasks using the EXACT same
event extraction protocol from Ekstedt & Skantze (Interspeech 2022).

Tasks:
  S/H   -- Shift vs Hold        (during silence: who speaks next?)
  S/L   -- Short vs Long        (at onset: BC or full turn?)
  S-P   -- Shift Prediction     (during speech: will a shift happen?)
  BC-P  -- Backchannel Predict  (during speech: will a BC happen?)

Event extraction:
  VAP's TurnTakingEvents on ground-truth 50Hz VAD (from processed .npz files).
  Events are identical for both models -- fair comparison.

Scoring:
  VAP:  p_now (S/H), p_future (S-P, S/L, BC-P) -- already computed, loaded from JSON.
  Ours: 16 frame-level signals -> LR probe fitted on val split, evaluated on test.

Metrics: wF1 (best threshold on test), balanced accuracy, AUC.

Usage:
  cd <repo_root>
  python -u evaluation/eval_table2.py --models B F --device cuda
"""

import argparse
import json
import random
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score

from evaluation.agent_action_eval import load_model as _load_model, _session_exists, _load_session
from evaluation.agent_action_eval import run_inference as _run_inference

REPO_ROOT = Path(__file__).resolve().parent.parent

SWB_PROCESSED = REPO_ROOT / "data" / "switchboard_processed"
SWB_SPLITS    = REPO_ROOT / "data" / "switchboard_splits.json"
VAP_RESULTS   = REPO_ROOT / "results" / "vap_baseline" / "vap_4task_results.json"
OUTPUT_DIR    = REPO_ROOT / "results" / "table2"

OUR_FRAME_HZ = 12.5
VAP_FRAME_HZ = 50
FRAME_RATIO  = VAP_FRAME_HZ / OUR_FRAME_HZ   # 4.0
CHUNK_FRAMES = 250
NUM_FVAD_BINS = 4

TASK_NAMES = {
    "sh": "S/H",
    "sl": "S/L",
    "sp": "S-P",
    "bp": "BC-P",
}

SIGNAL_NAMES_RELATIVE = [
    "eot_spk", "eot_other",
    "hold_spk", "hold_other",
    "bot_spk", "bot_other",
    "bc_spk", "bc_other",
    "vad_spk", "vad_other",
    "fvad_spk_b0", "fvad_spk_b1", "fvad_spk_b2", "fvad_spk_b3",
    "fvad_other_b0", "fvad_other_b1", "fvad_other_b2", "fvad_other_b3",
]

MODEL_REGISTRY = {
    "A": {"name": "A -- LoRA (main)",    "checkpoint": "checkpoints/stage2/model_A/best.pt"},
    "B": {"name": "B -- LoRA + CB",      "checkpoint": "checkpoints/stage2/model_B/best.pt"},
    "C": {"name": "C -- No Pretrain",    "checkpoint": "checkpoints/stage2/model_C/best.pt"},
    "D": {"name": "D -- LSTM",           "checkpoint": "checkpoints/stage2/model_D/best.pt"},
    "E": {"name": "E -- Full FT",        "checkpoint": "checkpoints/stage2/model_E/best.pt"},
    "F": {"name": "F -- Discrete",       "checkpoint": "checkpoints/stage2/model_F/best.pt"},
    "G": {"name": "G -- Text-Aware PT",  "checkpoint": "checkpoints/stage2/model_G/best.pt"},
}


# ===================================================================
# Model loading & inference (reused from agent_action_eval)
# ===================================================================

def load_model(checkpoint_path, device="cuda"):
    return _load_model(checkpoint_path, device)


@torch.no_grad()
def run_inference(model, npz_data, input_mode, device="cuda"):
    """Run inference, return dict of signal arrays at 12.5Hz."""
    return _run_inference(model, npz_data, input_mode, device)


# ===================================================================
# VAP event extraction
# ===================================================================

def extract_vap_events(vad_50hz_ch0, vad_50hz_ch1):
    """Extract all 4 task events using VAP's TurnTakingEvents."""
    import sys
    random.seed(42)
    sys.path.insert(0, str(REPO_ROOT / "baselines" / "vap"))
    from vap.events.events import TurnTakingEvents, EventConfig

    T = min(len(vad_50hz_ch0), len(vad_50hz_ch1))
    vad = torch.zeros(1, T, 2)
    vad[0, :, 0] = torch.from_numpy(vad_50hz_ch0[:T].astype(np.float32))
    vad[0, :, 1] = torch.from_numpy(vad_50hz_ch1[:T].astype(np.float32))
    duration_s = T / VAP_FRAME_HZ
    conf = EventConfig(frame_hz=VAP_FRAME_HZ, max_time=int(duration_s) + 1)
    eventer = TurnTakingEvents(conf)
    return eventer(vad)


# ===================================================================
# Feature extraction at event regions
# ===================================================================

def to_12hz(frame_50hz):
    """Convert 50Hz frame index to 12.5Hz frame index."""
    return int(frame_50hz / FRAME_RATIO)


def signals_mean_region_relative(preds, start_12hz, end_12hz, spk, other):
    """Mean of 18-dim SPEAKER-RELATIVE signals over a region at 12.5Hz.

    Reorders channels so:
      dims 0,2,4,...  = signals for 'spk'  (the relevant speaker)
      dims 1,3,5,...  = signals for 'other' (the other speaker)

    This way the LR sees consistent feature semantics regardless of which
    physical channel the speaker is on.
    """
    T = preds["eot"].shape[0]
    s = min(max(0, start_12hz), T - 1)
    e = min(max(s + 1, end_12hz), T)
    vec = []
    for key in ["eot", "hold", "bot", "bc", "vad"]:
        vec.append(preds[key][s:e, spk].mean())
        vec.append(preds[key][s:e, other].mean())
    # FVAD: 8 bins = [ch0_b0..ch0_b3, ch1_b0..ch1_b3]
    for b in range(NUM_FVAD_BINS):
        vec.append(preds["fvad"][s:e, spk * NUM_FVAD_BINS + b].mean())
    for b in range(NUM_FVAD_BINS):
        vec.append(preds["fvad"][s:e, other * NUM_FVAD_BINS + b].mean())
    return np.array(vec, dtype=np.float32)


def extract_task_features(preds, events):
    """Extract SPEAKER-RELATIVE features + labels for all 4 tasks.

    For each event (start_50, end_50, speaker):
      - 'speaker' = the relevant speaker for that event
        (next_speaker for shift, same_speaker for hold, bc_speaker for BC, etc.)
      - Features are reordered so dim 0 = speaker, dim 1 = other

    Task semantics of 'speaker' field (from VAP's events.py):
      S/H shift:          speaker = next_speaker (who WILL speak)
      S/H hold:           speaker = same_speaker (who WAS and WILL speak)
      S-P pred_shift:     speaker = next_speaker (shift target)
      S-P pred_shift_neg: speaker = same_speaker (current speaker, no shift)
      S/L long:           speaker = the one starting the long utterance
      S/L short:          speaker = the one starting the short (BC) utterance
      BC-P pos:           speaker = the one who WILL produce the BC
      BC-P neg:           speaker = the potential (but non-occurring) BC producer

    CRITICAL: For S-P, the 'speaker' field flips between current and next
    speaker across pos/neg. Using it directly as the reorder key would leak
    the label through VAD (pos: vad_spk~0, neg: vad_spk~1). We fix this by
    always extracting relative to the CURRENT speaker for S-P.
    """
    T_ours = preds["eot"].shape[0]
    task_data = {k: ([], []) for k in TASK_NAMES}

    def region_feats(start_50, end_50, spk):
        s = to_12hz(start_50)
        e = to_12hz(end_50)
        other = 1 - spk
        if s >= T_ours or e <= 0:
            return None
        return signals_mean_region_relative(preds, s, e, spk, other)

    # -- S/H: Shift vs Hold (during silence) --
    # speaker = who speaks next. Both channels silent -> no VAD leakage.
    for start, end, speaker in events.get("shift", [[]])[0]:
        f = region_feats(start, end, speaker)
        if f is not None:
            task_data["sh"][0].append(f)
            task_data["sh"][1].append(1)

    for start, end, speaker in events.get("hold", [[]])[0]:
        f = region_feats(start, end, speaker)
        if f is not None:
            task_data["sh"][0].append(f)
            task_data["sh"][1].append(0)

    # -- S/L: Short vs Long (at onset) --
    # speaker = who is starting to speak. Consistent role -> no leakage.
    for start, end, speaker in events.get("long", [[]])[0]:
        f = region_feats(start, end, speaker)
        if f is not None:
            task_data["sl"][0].append(f)
            task_data["sl"][1].append(1)

    for start, end, speaker in events.get("short", [[]])[0]:
        f = region_feats(start, end, speaker)
        if f is not None:
            task_data["sl"][0].append(f)
            task_data["sl"][1].append(0)

    # -- S-P: Shift Prediction (during speech) --
    # IMPORTANT: Extract relative to CURRENT speaker (consistent role).
    #   pred_shift:     event speaker = next_speaker -> current = 1 - speaker
    #   pred_shift_neg: event speaker = same_speaker -> current = speaker
    for start, end, speaker in events.get("pred_shift", [[]])[0]:
        current_speaker = 1 - speaker
        f = region_feats(start, end, current_speaker)
        if f is not None:
            task_data["sp"][0].append(f)
            task_data["sp"][1].append(1)

    for start, end, speaker in events.get("pred_shift_neg", [[]])[0]:
        current_speaker = speaker
        f = region_feats(start, end, current_speaker)
        if f is not None:
            task_data["sp"][0].append(f)
            task_data["sp"][1].append(0)

    # -- BC-P: Backchannel Prediction (during speech) --
    # speaker = listener (BC producer or potential BC producer).
    # Both pos and neg have the same role (listener), so no leakage.
    for start, end, speaker in events.get("pred_backchannel", [[]])[0]:
        f = region_feats(start, end, speaker)
        if f is not None:
            task_data["bp"][0].append(f)
            task_data["bp"][1].append(1)

    for start, end, speaker in events.get("pred_backchannel_neg", [[]])[0]:
        f = region_feats(start, end, speaker)
        if f is not None:
            task_data["bp"][0].append(f)
            task_data["bp"][1].append(0)

    return task_data


# ===================================================================
# LR fitting & evaluation
# ===================================================================

def fit_lr_per_task(task_features):
    """Fit LR + scaler on val features per task. Returns fitted models."""
    fitted = {}
    for task_key in TASK_NAMES:
        X_list, y_list = task_features[task_key]
        if len(X_list) == 0:
            print(f"    [{TASK_NAMES[task_key]}] No val events -- skipping LR fit")
            fitted[task_key] = None
            continue
        X = np.stack(X_list)
        y = np.array(y_list, dtype=int)
        n_pos, n_neg = int(y.sum()), int((1 - y).sum())
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        lr = LogisticRegression(max_iter=2000, class_weight="balanced",
                                solver="lbfgs", random_state=42)
        lr.fit(X_scaled, y)
        fitted[task_key] = {"lr": lr, "scaler": scaler}
        print(f"    [{TASK_NAMES[task_key]}] Fitted LR on {len(y)} events "
              f"(pos={n_pos}, neg={n_neg})")
    return fitted


def evaluate_lr_per_task(task_features, fitted):
    """Evaluate fitted LR on test features. Returns metrics per task."""
    results = {}
    for task_key, task_name in TASK_NAMES.items():
        X_list, y_list = task_features[task_key]
        if len(X_list) == 0 or fitted.get(task_key) is None:
            results[task_name] = {"n": 0, "wF1": 0, "bAcc": 0, "AUC": 0}
            continue
        X = np.stack(X_list)
        y = np.array(y_list, dtype=int)
        if len(np.unique(y)) < 2:
            results[task_name] = {"n": len(y), "wF1": 0, "bAcc": 0, "AUC": 0}
            continue

        lr = fitted[task_key]["lr"]
        scaler = fitted[task_key]["scaler"]
        X_scaled = scaler.transform(X)
        proba = lr.predict_proba(X_scaled)[:, 1]

        auc = float(roc_auc_score(y, proba))

        best_f1, best_t = 0.0, 0.5
        for t in np.arange(0.05, 0.96, 0.01):
            preds_bin = (proba >= t).astype(int)
            f1 = f1_score(y, preds_bin, average="weighted", zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, t

        preds_best = (proba >= best_t).astype(int)
        bacc = float(balanced_accuracy_score(y, preds_best))

        n_pos = int(y.sum())
        results[task_name] = {
            "n": int(len(y)),
            "n_pos": n_pos,
            "n_neg": int(len(y) - n_pos),
            "wF1": round(float(best_f1), 4),
            "bAcc": round(bacc, 4),
            "AUC": round(auc, 4),
            "threshold": round(float(best_t), 3),
        }
    return results


# ===================================================================
# Session processing
# ===================================================================

def process_sessions(model, input_mode, session_ids, device, label="", processed_dir=None):
    """Run inference + event extraction on a list of sessions.
    Returns accumulated task_features dict."""
    task_features = {k: ([], []) for k in TASK_NAMES}
    skipped = 0
    _processed = Path(processed_dir) if processed_dir else SWB_PROCESSED

    for i, sid in enumerate(session_ids):
        npz = _load_session(_processed, sid)
        if npz is None:
            skipped += 1
            continue

        if input_mode == "continuous" and "mimi_feat_ch0" not in npz:
            skipped += 1
            npz.close()
            continue

        vad0 = npz["vad_ch0_50hz"]
        vad1 = npz["vad_ch1_50hz"]
        events = extract_vap_events(vad0, vad1)

        preds = run_inference(model, npz, input_mode, device)
        session_feats = extract_task_features(preds, events)

        for k in TASK_NAMES:
            task_features[k][0].extend(session_feats[k][0])
            task_features[k][1].extend(session_feats[k][1])

        npz.close()
        del preds

        if (i + 1) % 20 == 0 or (i + 1) == len(session_ids):
            counts = {TASK_NAMES[k]: len(task_features[k][1]) for k in TASK_NAMES}
            print(f"    {label} [{i+1:>3d}/{len(session_ids)}]  {counts}")

    if skipped:
        print(f"    Skipped {skipped} sessions (missing .npz or features)")

    return task_features


# ===================================================================
# Main
# ===================================================================

def main():
    parser = argparse.ArgumentParser(description="Table 2: VAP Protocol Evaluation")
    parser.add_argument("--models", nargs="*", default=["B"],
                        help="Model IDs (default: B)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-val", type=int, default=None)
    parser.add_argument("--max-test", type=int, default=None)
    parser.add_argument("--data-dir", default=None,
                        help="Path to data directory (default: <repo_root>/data)")
    parser.add_argument("--checkpoint", default=None,
                        help="Override checkpoint path for the selected model (absolute path)")
    args = parser.parse_args()

    data_root = Path(args.data_dir) if args.data_dir else REPO_ROOT / "data"
    swb_processed = data_root / "switchboard_processed_npy"
    swb_splits = data_root / "switchboard_splits.json"

    print("=" * 70)
    print("  Table 2: VAP Protocol -- Frame-Level Evaluation")
    print("  Events: VAP TurnTakingEvents on GT 50Hz VAD")
    print("  Scoring: LR probe (fit on val, eval on test)")
    print("=" * 70)

    with open(swb_splits) as f:
        splits_data = json.load(f)
    val_ids = sorted(s for s, sp in splits_data["splits"].items()
                     if sp == "val" and _session_exists(swb_processed, s))
    test_ids = sorted(s for s, sp in splits_data["splits"].items()
                      if sp == "test" and _session_exists(swb_processed, s))
    if args.max_val:
        val_ids = val_ids[:args.max_val]
    if args.max_test:
        test_ids = test_ids[:args.max_test]
    print(f"  Val: {len(val_ids)} sessions, Test: {len(test_ids)} sessions")

    # Load VAP reference results
    vap_results = None
    if VAP_RESULTS.exists():
        with open(VAP_RESULTS) as f:
            vap_results = json.load(f)
        print(f"  Loaded VAP results from {VAP_RESULTS}")

    all_model_results = {}

    for model_id in args.models:
        model_id = model_id.upper()
        if model_id not in MODEL_REGISTRY:
            print(f"\n  Unknown model: {model_id}")
            continue
        info = MODEL_REGISTRY[model_id]
        name = info["name"]
        ckpt_path = Path(args.checkpoint) if args.checkpoint else REPO_ROOT / info["checkpoint"]
        if not ckpt_path.exists():
            print(f"\n  [{model_id}] Checkpoint not found: {ckpt_path}")
            continue

        print(f"\n{'=' * 70}")
        print(f"  {name}")
        print(f"{'=' * 70}")

        model, input_mode = load_model(str(ckpt_path), args.device)
        print(f"  input_mode={input_mode}")

        # -- Val: extract features + fit LR --
        print(f"\n  Processing val ({len(val_ids)} sessions)...")
        val_features = process_sessions(model, input_mode, val_ids, args.device,
                                        label=f"{model_id}-val",
                                        processed_dir=swb_processed)
        print(f"\n  Fitting LR on val...")
        fitted = fit_lr_per_task(val_features)
        del val_features

        # -- Test: extract features + evaluate --
        print(f"\n  Processing test ({len(test_ids)} sessions)...")
        test_features = process_sessions(model, input_mode, test_ids, args.device,
                                         label=f"{model_id}-test",
                                         processed_dir=swb_processed)
        print(f"\n  Evaluating on test...")
        results = evaluate_lr_per_task(test_features, fitted)
        all_model_results[model_id] = {"name": name, "results": results}
        del model, test_features, fitted
        torch.cuda.empty_cache()

        # Print per-model results
        print(f"\n  {name} -- Results:")
        print(f"    {'Task':<8s} {'wF1':>8s} {'bAcc':>8s} {'AUC':>8s} {'N':>6s}")
        print(f"    {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*6}")
        for task_name in ["S/H", "S/L", "S-P", "BC-P"]:
            m = results.get(task_name, {})
            print(f"    {task_name:<8s} {m.get('wF1',0):>8.4f} {m.get('bAcc',0):>8.4f} "
                  f"{m.get('AUC',0):>8.4f} {m.get('n',0):>6d}")

    # ===================================================================
    # Comparison table
    # ===================================================================
    print(f"\n\n{'=' * 70}")
    print("  COMPARISON TABLE (Table 2)")
    print(f"{'=' * 70}")

    vap_paper = {"S/H": 0.899, "S/L": 0.786, "S-P": 0.733, "BC-P": 0.723}

    header = f"  {'Model':<20s} {'Mod.':>6s} {'Params':>8s}"
    for task in ["S/H", "S/L", "S-P", "BC-P"]:
        header += f" {task+' wF1':>10s} {task+' bAcc':>10s} {task+' AUC':>10s}"
    print(header)
    print("  " + "-" * (20 + 6 + 8 + 4 * 30 + 10))

    # VAP paper row
    row = f"  {'VAP (paper)':<20s} {'Audio':>6s} {'5.8M':>8s}"
    for task in ["S/H", "S/L", "S-P", "BC-P"]:
        row += f" {vap_paper[task]:>10.3f} {'--':>10s} {'--':>10s}"
    print(row)

    # VAP our eval row
    if vap_results:
        row = f"  {'VAP (our eval)':<20s} {'Audio':>6s} {'5.8M':>8s}"
        task_map = {"S/H": "Shift/Hold", "S/L": "Short/Long",
                    "S-P": "Shift-Pred", "BC-P": "BC-Pred"}
        for task in ["S/H", "S/L", "S-P", "BC-P"]:
            m = vap_results.get(task_map[task], {})
            row += f" {m.get('wF1',0):>10.3f} {m.get('bAcc',0):>10.3f} {m.get('AUC',0):>10.3f}"
        print(row)

    # Our models
    for model_id, data in all_model_results.items():
        row = f"  {data['name']:<20s} {'Audio':>6s} {'0.5B':>8s}"
        for task in ["S/H", "S/L", "S-P", "BC-P"]:
            m = data["results"].get(task, {})
            row += f" {m.get('wF1',0):>10.3f} {m.get('bAcc',0):>10.3f} {m.get('AUC',0):>10.3f}"
        print(row)

    print(f"\n  VAP paper: 11-fold CV, Interspeech 2022.")

    # -- Save --
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_data = {
        "vap_paper": vap_paper,
        "vap_our_eval": vap_results,
    }
    for model_id, data in all_model_results.items():
        save_data[model_id] = data
    out_path = OUTPUT_DIR / "table2_results.json"
    with open(out_path, "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"\n  Saved to {out_path}")


if __name__ == "__main__":
    main()
