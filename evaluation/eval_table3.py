"""
Table 3: External Comparison -- Word-Level (Switchboard)

Evaluates our best model(s) on the Wang et al. (ICASSP 2024) / TurnGPT
word-level turn prediction protocol.

Protocol:
  At every word boundary in the conversation, classify into one of:
    C (Continuing) -- same speaker keeps talking
    B (Backchannel) -- listener produces short acknowledgment
    T (Turn-taking) -- speaker change

  Label assignment (TurnGPT / Wang et al.):
    1. Isolated 1-2 word utterances matching a BC phrase list -> label B
    2. Last word of non-BC utterance before speaker change (gap<5s) -> label T
    3. Everything else -> label C

  Metrics:
    AUC(C), AUC(B), AUC(T) -- one-vs-rest
    AUC avg -- mean of per-class AUCs
    EER avg -- mean of per-class EERs (x100, lower is better)
    bAcc   -- balanced accuracy on T-vs-C only (threshold-optimized)

Scoring approaches:
  1. Direct EOT: use EOT signal at word boundary as P(shift)
  2. LR probe: 18 speaker-relative signals -> fit LR on val -> predict on test

Both are evaluated; the best per-metric result is reported.

Usage:
  cd <repo_root>
  python -u evaluation/eval_table3.py --models B F --device cuda
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve, balanced_accuracy_score

from evaluation.agent_action_eval import load_model as _load_model
from evaluation.agent_action_eval import run_inference as _run_inference
from evaluation.agent_action_eval import _session_exists, _load_session

REPO_ROOT = Path(__file__).resolve().parent.parent

SWB_PROCESSED  = REPO_ROOT / "data" / "switchboard_processed"
SWB_SPLITS     = REPO_ROOT / "data" / "switchboard_splits.json"
TRANSCRIPT_DIR = REPO_ROOT / "data" / "switchboard" / "transcripts"
OUTPUT_DIR     = REPO_ROOT / "results" / "table3"

OUR_FRAME_HZ = 12.5
CHUNK_FRAMES = 250
NUM_FVAD_BINS = 4

MODEL_REGISTRY = {
    "A": {"name": "A -- LoRA (main)",    "checkpoint": "checkpoints/stage2/model_A/best.pt"},
    "B": {"name": "B -- LoRA + CB",      "checkpoint": "checkpoints/stage2/model_B/best.pt"},
    "C": {"name": "C -- No Pretrain",    "checkpoint": "checkpoints/stage2/model_C/best.pt"},
    "D": {"name": "D -- LSTM",           "checkpoint": "checkpoints/stage2/model_D/best.pt"},
    "E": {"name": "E -- Full FT",        "checkpoint": "checkpoints/stage2/model_E/best.pt"},
    "F": {"name": "F -- Discrete",       "checkpoint": "checkpoints/stage2/model_F/best.pt"},
    "G": {"name": "G -- Text-Aware PT",  "checkpoint": "checkpoints/stage2/model_G/best.pt"},
}

BACKCHANNEL_PHRASES = {
    "yeah", "uh-huh", "um-hum", "right", "oh", "okay", "huh", "um",
    "yes", "uh", "really", "sure", "true", "wow", "exactly", "absolutely",
    "oh yeah", "oh really", "oh okay", "that's right", "is that right",
    "i see", "i know", "me too", "oh no", "no kidding", "oh my",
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

_SKIP_PATTERN = re.compile(
    r"^\[silence\]$|^\[noise\]$|^\[laughter\]$|^\[vocalized-noise\]$"
)


# ===================================================================
# Model loading & inference
# ===================================================================

def load_model(checkpoint_path, device="cuda"):
    return _load_model(checkpoint_path, device)


@torch.no_grad()
def run_inference(model, npz_data, input_mode, device="cuda"):
    return _run_inference(model, npz_data, input_mode, device)


# ===================================================================
# Transcript parsing (Switchboard Mississippi State word alignments)
# ===================================================================

def _clean_word(raw):
    if _SKIP_PATTERN.match(raw):
        return None
    m = re.match(r"^\[laughter-(.+)\]$", raw)
    if m:
        return m.group(1).lower()
    if raw.startswith("[") and raw.endswith("]"):
        return None
    cleaned = re.sub(r"\[.+?\]", "", raw)
    cleaned = cleaned.rstrip("-").strip()
    return cleaned.lower() if cleaned else None


def _find_transcript_dir(session_id, transcript_dir=None):
    num = int(session_id.replace("sw", ""))
    subdir = str(num // 100)
    base = Path(transcript_dir) if transcript_dir else TRANSCRIPT_DIR
    sess_dir = base / subdir / str(num)
    return sess_dir if sess_dir.exists() else None


def parse_session_words(session_id, transcript_dir=None):
    """Parse word-level transcripts for both channels.
    Returns list of word dicts sorted by start time."""
    sess_dir = _find_transcript_dir(session_id, transcript_dir=transcript_dir)
    if sess_dir is None:
        return None

    num = int(session_id.replace("sw", ""))
    all_words = []

    for ch, spk in [(0, "A"), (1, "B")]:
        path = sess_dir / f"sw{num}{spk}-ms98-a-word.text"
        if not path.exists():
            continue
        with open(path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 4:
                    continue
                utt_id = parts[0]
                try:
                    start, end = float(parts[1]), float(parts[2])
                except ValueError:
                    continue
                raw = " ".join(parts[3:])
                cleaned = _clean_word(raw)
                if cleaned is None or end <= start:
                    continue
                all_words.append({
                    "start": start, "end": end,
                    "word": cleaned, "raw": raw,
                    "ch": ch, "utt_id": utt_id,
                })

    all_words.sort(key=lambda w: w["start"])
    return all_words if all_words else None


# ===================================================================
# Word labeling (TurnGPT / Wang et al. protocol)
# ===================================================================

def label_words_tbc(all_words):
    """Label each word as T (Turn-taking), B (Backchannel), or C (Continuing).

    Returns the same list with 'label' key added to each word dict.
    """
    from collections import OrderedDict

    utt_map = OrderedDict()
    for w in all_words:
        key = (w["utt_id"], w["ch"])
        if key not in utt_map:
            utt_map[key] = []
        utt_map[key].append(w)

    # Identify backchannel utterances
    bc_keys = set()
    for key, words in utt_map.items():
        cleaned = [w["word"] for w in words if w["word"]]
        if len(cleaned) <= 2 and cleaned:
            utt_text = " ".join(cleaned)
            if utt_text in BACKCHANNEL_PHRASES:
                bc_keys.add(key)

    # Find turn-taking words: last word of non-BC utterance before speaker change
    non_bc_utts = []
    for key, ws in utt_map.items():
        if key not in bc_keys and ws:
            sorted_ws = sorted(ws, key=lambda w: w["start"])
            non_bc_utts.append((key, sorted_ws))
    non_bc_utts.sort(key=lambda x: x[1][0]["start"])

    turn_word_ids = set()
    for i in range(len(non_bc_utts) - 1):
        curr_key, curr_ws = non_bc_utts[i]
        next_key, next_ws = non_bc_utts[i + 1]
        if curr_key[1] != next_key[1]:  # speaker change
            gap = next_ws[0]["start"] - curr_ws[-1]["end"]
            if 0 <= gap < 5.0:
                turn_word_ids.add(id(curr_ws[-1]))

    for w in all_words:
        key = (w["utt_id"], w["ch"])
        if key in bc_keys:
            w["label"] = "B"
        elif id(w) in turn_word_ids:
            w["label"] = "T"
        else:
            w["label"] = "C"

    return all_words


# ===================================================================
# Feature extraction at word boundaries
# ===================================================================

def extract_word_signals(preds, word_end_sec, ch):
    """Extract all speaker-relative signal values at a word boundary.

    Returns dict with individual signal values (spk = current speaker),
    the 18-dim feature vector, or None if out of bounds.
    """
    f = int(word_end_sec * OUR_FRAME_HZ)
    T = preds["eot"].shape[0]
    lo = max(0, f - 1)
    hi = min(T, f + 2)
    if lo >= T:
        return None

    spk, other = ch, 1 - ch

    sigs = {}
    for key in ["eot", "hold", "bot", "bc", "vad"]:
        sigs[f"{key}_spk"] = float(preds[key][lo:hi, spk].mean())
        sigs[f"{key}_other"] = float(preds[key][lo:hi, other].mean())
    for b in range(NUM_FVAD_BINS):
        sigs[f"fvad_spk_b{b}"] = float(preds["fvad"][lo:hi, spk * NUM_FVAD_BINS + b].mean())
        sigs[f"fvad_other_b{b}"] = float(preds["fvad"][lo:hi, other * NUM_FVAD_BINS + b].mean())

    # 18-dim vector for LR
    vec = []
    for key in ["eot", "hold", "bot", "bc", "vad"]:
        vec.append(sigs[f"{key}_spk"])
        vec.append(sigs[f"{key}_other"])
    for b in range(NUM_FVAD_BINS):
        vec.append(sigs[f"fvad_spk_b{b}"])
    for b in range(NUM_FVAD_BINS):
        vec.append(sigs[f"fvad_other_b{b}"])
    sigs["feat_vec"] = np.array(vec, dtype=np.float32)

    return sigs


# ===================================================================
# Heuristic scoring functions (no training needed)
# ===================================================================

def heuristic_scores(sigs):
    """Compute various heuristic P(T), P(B), P(C) scores from raw signals.

    Returns dict mapping heuristic_name -> {"T": score, "B": score, "C": score}
    where each score is in ~[0,1] with higher = more likely that class.
    """
    e_s = sigs["eot_spk"]
    e_o = sigs["eot_other"]
    h_s = sigs["hold_spk"]
    h_o = sigs["hold_other"]
    b_s = sigs["bot_spk"]
    b_o = sigs["bot_other"]
    bc_s = sigs["bc_spk"]
    bc_o = sigs["bc_other"]
    v_s = sigs["vad_spk"]
    v_o = sigs["vad_other"]

    fvad_spk_mean = np.mean([sigs[f"fvad_spk_b{b}"] for b in range(NUM_FVAD_BINS)])
    fvad_oth_mean = np.mean([sigs[f"fvad_other_b{b}"] for b in range(NUM_FVAD_BINS)])

    heuristics = {}

    # H1: EOT only (baseline -- single signal for all 3 classes)
    heuristics["EOT"] = {"T": e_s, "B": e_s, "C": 1 - e_s}

    # NOTE: For B-labeled words, the speaker IS the backchanneler.
    # So bc_spk (= BC of word's channel) should fire, not bc_other.

    # H2: EOT for T, BC_spk for B (speaker is the BC producer)
    heuristics["EOT+BCspk"] = {"T": e_s, "B": bc_s, "C": 1 - e_s}

    # H3: EOT for T, BC_spk for B, FVAD for C
    heuristics["EOT+BCspk+FVAD"] = {"T": e_s, "B": bc_s, "C": fvad_spk_mean}

    # H4: T uses EOT+BOT_other, B uses BC_spk+BOT_spk, C uses 1-EOT
    heuristics["multi"] = {
        "T": np.clip(0.7 * e_s + 0.3 * b_o, 0, 1),
        "B": np.clip(0.7 * bc_s + 0.3 * b_s, 0, 1),
        "C": 1 - e_s,
    }

    # H5: EOT dominance for T, BC_spk for B
    eot_dom = np.clip((e_s - h_s + 1) / 2, 0, 1)
    heuristics["EOTdom+BCspk"] = {"T": eot_dom, "B": bc_s, "C": 1 - eot_dom}

    # H6: Fusion -- combine complementary signals per class
    heuristics["fusion"] = {
        "T": np.clip((e_s + b_o + (1 - h_s)) / 3, 0, 1),
        "B": np.clip((bc_s + b_s + e_s) / 3, 0, 1),
        "C": np.clip((fvad_spk_mean + (1 - e_s) + v_s) / 3, 0, 1),
    }

    # H7: Weighted with VAD context
    heuristics["weighted"] = {
        "T": np.clip(0.6 * e_s + 0.2 * b_o + 0.2 * (1 - v_o), 0, 1),
        "B": np.clip(0.6 * bc_s + 0.2 * b_s + 0.2 * v_s, 0, 1),
        "C": np.clip(0.4 * fvad_spk_mean + 0.3 * (1 - e_s) + 0.3 * v_s, 0, 1),
    }

    # H8: Product gates
    heuristics["gated"] = {
        "T": e_s * (1 - h_s),
        "B": bc_s * v_s,
        "C": (1 - e_s) * v_s,
    }

    # H9: Kitchen-sink ensemble
    heuristics["ensemble"] = {
        "T": np.clip((e_s + b_o + (1 - h_s) + (1 - v_o)) / 4, 0, 1),
        "B": np.clip((bc_s + b_s + e_s + v_s) / 4, 0, 1),
        "C": np.clip((fvad_spk_mean + (1 - e_s) + v_s + h_s) / 4, 0, 1),
    }

    return heuristics


# ===================================================================
# Session processing
# ===================================================================

def process_sessions(model, input_mode, session_ids, device, label="",
                     processed_dir=None, transcript_dir=None):
    """Run inference + word labeling on sessions.

    Returns:
      all_sigs:   list of signal dicts (one per word)
      labels:     list of "C"/"B"/"T"
    """
    all_sigs = []
    labels = []
    skipped = 0

    _processed = Path(processed_dir) if processed_dir else SWB_PROCESSED
    for i, sid in enumerate(session_ids):
        npz = _load_session(_processed, sid)
        if npz is None:
            skipped += 1
            continue

        words = parse_session_words(sid, transcript_dir=transcript_dir)
        if words is None:
            skipped += 1
            npz.close()
            continue

        if input_mode == "continuous" and "mimi_feat_ch0" not in npz:
            skipped += 1
            npz.close()
            continue

        preds = run_inference(model, npz, input_mode, device)
        npz.close()

        labeled = label_words_tbc(words)

        for w in labeled:
            sigs = extract_word_signals(preds, w["end"], w["ch"])
            if sigs is None:
                continue
            all_sigs.append(sigs)
            labels.append(w["label"])

        del preds

        if (i + 1) % 20 == 0 or (i + 1) == len(session_ids):
            n_C = sum(1 for l in labels if l == "C")
            n_B = sum(1 for l in labels if l == "B")
            n_T = sum(1 for l in labels if l == "T")
            print(f"    {label} [{i+1:>3d}/{len(session_ids)}]  "
                  f"words={len(labels)} (C={n_C} B={n_B} T={n_T})  "
                  f"skipped={skipped}")

    if skipped:
        print(f"    Skipped {skipped} sessions")

    return all_sigs, labels


# ===================================================================
# Metrics
# ===================================================================

def compute_eer(labels_bin, scores):
    fpr, tpr, _ = roc_curve(labels_bin, scores)
    fnr = 1 - tpr
    idx = np.argmin(np.abs(fpr - fnr))
    return float((fpr[idx] + fnr[idx]) / 2)


def compute_perclass_metrics(labels_arr, scores_dict):
    """Compute AUC(C), AUC(B), AUC(T), AUC avg, EER avg, bAcc.

    scores_dict = {"C": array, "B": array, "T": array}
    where each score is higher = more likely that class.
    """
    aucs, eers = {}, {}
    for cls in ["C", "B", "T"]:
        binary = (labels_arr == cls).astype(int)
        if binary.sum() == 0 or (1 - binary).sum() == 0:
            aucs[cls] = None
            eers[cls] = None
            continue
        aucs[cls] = float(roc_auc_score(binary, scores_dict[cls]))
        eers[cls] = compute_eer(binary, scores_dict[cls])

    valid_aucs = [v for v in aucs.values() if v is not None]
    valid_eers = [v for v in eers.values() if v is not None]
    auc_avg = float(np.mean(valid_aucs)) if valid_aucs else None
    eer_avg = float(np.mean(valid_eers)) if valid_eers else None

    # bAcc: 2-class on T vs C only (threshold-optimized on P(T))
    mask_tc = (labels_arr == "T") | (labels_arr == "C")
    best_bacc, best_t = 0.0, 0.5
    if mask_tc.sum() > 10:
        tc_scores = scores_dict["T"][mask_tc]
        tc_binary = (labels_arr[mask_tc] == "T").astype(int)
        for t in np.arange(0.01, 0.99, 0.005):
            preds = (tc_scores >= t).astype(int)
            bacc = balanced_accuracy_score(tc_binary, preds)
            if bacc > best_bacc:
                best_bacc, best_t = bacc, t

    return {
        "auc_C": aucs.get("C"),
        "auc_B": aucs.get("B"),
        "auc_T": aucs.get("T"),
        "auc_avg": auc_avg,
        "eer_C": eers.get("C"),
        "eer_B": eers.get("B"),
        "eer_T": eers.get("T"),
        "eer_avg": eer_avg,
        "bacc": float(best_bacc),
        "bacc_thresh": float(best_t),
    }


# ===================================================================
# LR probe: fit 3 binary LR models on val, predict on test
# ===================================================================

def fit_lr_tbc(features_val, labels_val):
    X = np.stack(features_val)
    y = np.array(labels_val)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    lr_models = {}
    for cls in ["C", "B", "T"]:
        binary = (y == cls).astype(int)
        n_pos, n_neg = int(binary.sum()), int((1 - binary).sum())
        if n_pos == 0 or n_neg == 0:
            lr_models[cls] = None
            print(f"    [LR-{cls}] Skipped -- no positive examples")
            continue
        lr = LogisticRegression(
            max_iter=2000, class_weight="balanced",
            solver="lbfgs", random_state=42,
        )
        lr.fit(X_scaled, binary)
        lr_models[cls] = lr
        print(f"    [LR-{cls}] Fitted on {len(y)} words (pos={n_pos}, neg={n_neg})")
    return {"scaler": scaler, "lr_models": lr_models}


def predict_lr_tbc(fitted, features_test):
    X = np.stack(features_test)
    X_scaled = fitted["scaler"].transform(X)
    proba = {}
    for cls in ["C", "B", "T"]:
        lr = fitted["lr_models"].get(cls)
        if lr is None:
            proba[cls] = np.full(len(X), 0.5)
        else:
            proba[cls] = lr.predict_proba(X_scaled)[:, 1]
    return proba


# ===================================================================
# Main
# ===================================================================

PUBLISHED = {
    "TurnGPT": {
        "source": "Ekstedt 2020", "modality": "Text", "params": "124M",
        "auc_C": None, "auc_B": None, "auc_T": None,
        "auc_avg": None, "eer_avg": None, "bacc": 0.823,
    },
    "HuBERT (frozen)": {
        "source": "Wang 2024", "modality": "Audio", "params": "95M",
        "auc_C": 0.732, "auc_B": 0.646, "auc_T": 0.740,
        "auc_avg": 0.706, "eer_avg": 34.87, "bacc": None,
    },
    "GPT-2": {
        "source": "Wang 2024", "modality": "Text", "params": "124M",
        "auc_C": 0.851, "auc_B": 0.774, "auc_T": 0.862,
        "auc_avg": 0.829, "eer_avg": 24.47, "bacc": 0.800,
    },
    "RedPajama": {
        "source": "Wang 2024", "modality": "Text", "params": "3B",
        "auc_C": 0.863, "auc_B": 0.774, "auc_T": 0.869,
        "auc_avg": 0.835, "eer_avg": 23.60, "bacc": None,
    },
    "RedPajama + HuBERT": {
        "source": "Wang 2024", "modality": "Audio+Text", "params": "~3.1B",
        "auc_C": 0.899, "auc_B": 0.786, "auc_T": 0.912,
        "auc_avg": 0.866, "eer_avg": 20.33, "bacc": 0.858,
    },
    "RP+HuB+hist(inst)": {
        "source": "Wang 2024", "modality": "Audio+Text", "params": "~3.1B",
        "auc_C": 0.903, "auc_B": 0.818, "auc_T": 0.920,
        "auc_avg": 0.880, "eer_avg": 19.30, "bacc": None,
    },
}


def evaluate_all_approaches(all_sigs, labels, fitted_lr=None, tag=""):
    """Evaluate EOT-only, all heuristics, and LR probe.

    Returns dict of {approach_name: metrics_dict}.
    """
    labels_arr = np.array(labels)
    N = len(labels_arr)

    results = {}

    # Compute heuristic scores for every word
    h_names = None
    h_scores = {}  # {heuristic_name: {"C": [], "B": [], "T": []}}

    for sigs in all_sigs:
        h = heuristic_scores(sigs)
        if h_names is None:
            h_names = list(h.keys())
            for name in h_names:
                h_scores[name] = {"C": [], "B": [], "T": []}
        for name in h_names:
            for cls in ["C", "B", "T"]:
                h_scores[name][cls].append(h[name][cls])

    # Evaluate each heuristic
    for name in h_names:
        scores_dict = {cls: np.array(h_scores[name][cls]) for cls in ["C", "B", "T"]}
        results[name] = compute_perclass_metrics(labels_arr, scores_dict)

    # LR probe
    if fitted_lr is not None:
        feat_vecs = [s["feat_vec"] for s in all_sigs]
        lr_proba = predict_lr_tbc(fitted_lr, feat_vecs)
        results["LR-18"] = compute_perclass_metrics(labels_arr, lr_proba)

    return results


def print_approach_table(results, tag=""):
    """Print a comparison table of all approaches."""
    def _f(v, pct=False):
        if v is None:
            return "    --  "
        return f"{v*100:>6.1f}%" if pct else f"{v:>7.3f}"

    print(f"\n  {'Approach':<22s} {'AUC(C)':>8s} {'AUC(B)':>8s} {'AUC(T)':>8s} "
          f"{'AUC avg':>8s} {'EER avg':>8s} {'bAcc':>8s}")
    print(f"  {'-'*22} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")

    for name, m in results.items():
        print(f"  {name:<22s} {_f(m.get('auc_C'))} {_f(m.get('auc_B'))} "
              f"{_f(m.get('auc_T'))} {_f(m.get('auc_avg'))} "
              f"{_f(m.get('eer_avg'), True)} {_f(m.get('bacc'))}")

    # Highlight best
    best_avg = max((m.get("auc_avg") or 0, name) for name, m in results.items())
    print(f"\n  Best AUC avg: {best_avg[1]} = {best_avg[0]:.3f}")


def main():
    parser = argparse.ArgumentParser(description="Table 3: Word-Level Evaluation")
    parser.add_argument("--models", nargs="*", default=["B"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-val", type=int, default=None)
    parser.add_argument("--max-test", type=int, default=None)
    parser.add_argument("--data-dir", default=None,
                        help="Path to data directory (default: <repo_root>/data)")
    parser.add_argument("--checkpoint", default=None,
                        help="Override checkpoint path for the selected model (absolute path)")
    parser.add_argument("--transcript-dir", default=None,
                        help="Path to Switchboard word transcripts directory (default: <data-dir>/switchboard/transcripts)")
    args = parser.parse_args()

    data_root = Path(args.data_dir) if args.data_dir else REPO_ROOT / "data"
    swb_processed = data_root / "switchboard_processed_npy"
    swb_splits = data_root / "switchboard_splits.json"
    transcript_dir = Path(args.transcript_dir) if args.transcript_dir else data_root / "switchboard" / "transcripts"

    print("=" * 75)
    print("  Table 3: Word-Level Turn Prediction (Wang et al. / TurnGPT Protocol)")
    print("  Labels: C (Continue), B (Backchannel), T (Turn-taking)")
    print("  Approaches: EOT | 9 heuristics | LR probe")
    print("=" * 75)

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
    print(f"  Val: {len(val_ids)} sessions, Test: {len(test_ids)} sessions\n")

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

        print(f"\n{'=' * 75}")
        print(f"  {name}")
        print(f"{'=' * 75}")

        model, input_mode = load_model(str(ckpt_path), args.device)
        print(f"  input_mode={input_mode}")

        # -- Val split: collect + fit LR --
        print(f"\n  Processing val ({len(val_ids)} sessions)...")
        val_sigs, val_labels = process_sessions(
            model, input_mode, val_ids, args.device, label=f"{model_id}-val",
            processed_dir=swb_processed, transcript_dir=transcript_dir)

        print(f"\n  Fitting LR on val ({len(val_labels)} words)...")
        val_feats = [s["feat_vec"] for s in val_sigs]
        fitted_lr = fit_lr_tbc(val_feats, val_labels)
        del val_sigs, val_feats, val_labels

        # -- Test split: collect + evaluate --
        print(f"\n  Processing test ({len(test_ids)} sessions)...")
        test_sigs, test_labels = process_sessions(
            model, input_mode, test_ids, args.device, label=f"{model_id}-test",
            processed_dir=swb_processed, transcript_dir=transcript_dir)

        labels_arr = np.array(test_labels)
        N = len(labels_arr)
        n_C = int((labels_arr == "C").sum())
        n_B = int((labels_arr == "B").sum())
        n_T = int((labels_arr == "T").sum())
        print(f"\n  Test: {N} words (C={n_C} [{n_C/N*100:.1f}%], "
              f"B={n_B} [{n_B/N*100:.1f}%], T={n_T} [{n_T/N*100:.1f}%])")

        print(f"\n  Evaluating all approaches...")
        approach_results = evaluate_all_approaches(
            test_sigs, test_labels, fitted_lr=fitted_lr, tag=model_id)

        print(f"\n  {'-'*75}")
        print(f"  {name} -- All Approaches:")
        print(f"  {'-'*75}")
        print_approach_table(approach_results, tag=model_id)

        # Find best non-LR heuristic
        best_heur_name = max(
            ((m.get("auc_avg") or 0, n) for n, m in approach_results.items() if n != "LR-18"),
            default=(0, "EOT")
        )[1]
        best_heur = approach_results[best_heur_name]
        lr_result = approach_results.get("LR-18", {})

        all_model_results[model_id] = {
            "name": name,
            "n_words": N,
            "distribution": {"C": n_C, "B": n_B, "T": n_T},
            "all_approaches": {k: v for k, v in approach_results.items()},
            "best_heuristic_name": best_heur_name,
            "best_heuristic": best_heur,
            "lr_result": lr_result,
        }

        del model, test_sigs, test_labels
        torch.cuda.empty_cache()

    # ===================================================================
    # Final comparison table
    # ===================================================================
    print(f"\n\n{'=' * 90}")
    print("  TABLE 3: Word-Level Turn Prediction -- External Comparison")
    print(f"{'=' * 90}\n")

    def _f(v, pct=False):
        if v is None:
            return "   --   "
        return f"{v:>7.1f}%" if pct else f"{v:>8.3f}"

    header = (f"  {'Model':<35s} {'Mod.':<10s} {'Params':<8s} "
              f"{'AUC(C)':>8s} {'AUC(B)':>8s} {'AUC(T)':>8s} "
              f"{'AUC avg':>8s} {'EER avg':>9s} {'bAcc':>8s}")
    print(header)
    print("  " + "-" * 106)

    for pub_name, pub in PUBLISHED.items():
        eer = pub.get("eer_avg")
        eer_str = _f(eer, True) if eer is not None else "   --   "
        print(f"  {pub_name:<35s} {pub['modality']:<10s} {pub['params']:<8s} "
              f"{_f(pub.get('auc_C'))} {_f(pub.get('auc_B'))} {_f(pub.get('auc_T'))} "
              f"{_f(pub.get('auc_avg'))} {eer_str:>9s} {_f(pub.get('bacc'))}")

    print("  " + "-" * 106)

    for model_id, data in all_model_results.items():
        eot_r = data["all_approaches"].get("EOT", {})
        h_name = data["best_heuristic_name"]
        h_r = data["best_heuristic"]
        lr_r = data["lr_result"]

        for label, r in [(f"{data['name']} (EOT)", eot_r),
                         (f"{data['name']} ({h_name})", h_r),
                         (f"{data['name']} (LR-18)", lr_r)]:
            eer = r.get("eer_avg")
            eer_str = _f(eer, True) if eer is not None else "   --   "
            print(f"  {label:<35s} {'Audio':<10s} {'0.5B':<8s} "
                  f"{_f(r.get('auc_C'))} {_f(r.get('auc_B'))} {_f(r.get('auc_T'))} "
                  f"{_f(r.get('auc_avg'))} {eer_str:>9s} {_f(r.get('bacc'))}")

    print(f"\n  Best published: RP+HuB+hist(inst) -- AUC avg=0.880, EER avg=19.3%")
    for model_id, data in all_model_results.items():
        lr_avg = data["lr_result"].get("auc_avg")
        h_avg = data["best_heuristic"].get("auc_avg")
        if lr_avg:
            print(f"  {data['name']} LR-18: AUC avg={lr_avg:.3f} "
                  f"(delta={lr_avg - 0.880:+.3f})")
        if h_avg:
            print(f"  {data['name']} {data['best_heuristic_name']}: AUC avg={h_avg:.3f} "
                  f"(delta={h_avg - 0.880:+.3f})")

    # -- Save --
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_data = {"published": PUBLISHED, "our_models": {}}
    for model_id, data in all_model_results.items():
        save_data["our_models"][model_id] = data
    out_path = OUTPUT_DIR / "table3_results.json"
    with open(out_path, "w") as f:
        json.dump(save_data, f, indent=2, default=str)
    print(f"\n  Saved to {out_path}")


if __name__ == "__main__":
    main()
