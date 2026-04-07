"""
Evaluate VAP on Table 1: 5-class agent actions + anticipation.

Two evaluation modes:
  1. VAP (native)  -- hand-crafted score per action, per-class AUC only
  2. VAP (LR-6)    -- 6-feature multinomial LR (p1-p4 bins + vad x 2)

Uses the SAME event extraction logic as agent_action_eval.py so events
are identical between VAP and our model evaluations.

Usage:
  cd <repo_root>
  python -u evaluation/eval_vap_baseline.py [--device cuda]
"""

import sys
import json
import argparse
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import torchaudio
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "baselines" / "vap"))

VAP_CKPT = REPO_ROOT / "baselines" / "vap" / "example" / "checkpoints" / "VAP_state_dict.pt"
OUTPUT_DIR = REPO_ROOT / "results" / "vap_baseline"

DATASET_PATHS = {
    "swb": {
        "processed": REPO_ROOT / "data" / "switchboard_processed",
        "splits": REPO_ROOT / "data" / "switchboard_splits.json",
        "audio": REPO_ROOT / "datasets" / "switchboard" / "audio_wav",
    },
    "oto": {
        "processed": REPO_ROOT / "data" / "otospeech_processed",
        "splits": REPO_ROOT / "data" / "splits.json",
        "audio": REPO_ROOT / "datasets" / "otospeech" / "audio",
    },
}


def get_data_paths(dataset="swb"):
    d = DATASET_PATHS[dataset]
    return d["audio"], d["processed"], d["splits"]

VAP_SR = 16000
VAP_HZ = 50
OUR_HZ = 12.5
MS_PER_FRAME = 1000.0 / OUR_HZ  # 80ms

CLASS_NAMES = ["start-talking", "continue-listening", "start-listening",
               "continue-talking", "backchannel"]

VAP_LR_FEATS = ["p1_agent", "p2_agent", "p3_agent", "p4_agent",
                "vad_user", "vad_agent"]


# --- VAP Model ---

def load_vap_model(device="cuda"):
    from vap.modules.VAP import VAP
    from vap.modules.encoder import EncoderCPC
    from vap.modules.modules import TransformerStereo
    encoder = EncoderCPC()
    transformer = TransformerStereo()
    model = VAP(encoder, transformer)
    sd = torch.load(str(VAP_CKPT), map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    model.to(device).eval()
    print(f"  VAP loaded ({sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params)")
    return model


@torch.no_grad()
def run_vap_inference(model, stereo_audio, device="cuda", chunk_s=20):
    """Run VAP, return per-bin probs (4 bins), p_now, p_future, vad at 50Hz.
    model.probs() already aggregates logits into p, p_now, p_future."""
    sr = model.sample_rate
    chunk_samples = chunk_s * sr
    n_samples = stereo_audio.shape[1]
    all_p, all_pn, all_pf, all_vad = [], [], [], []
    for start in range(0, n_samples, chunk_samples):
        end = min(start + chunk_samples, n_samples)
        if end - start < sr:
            continue
        chunk = stereo_audio[:, start:end].unsqueeze(0).to(device)
        out = model.probs(chunk)
        all_pn.append(out["p_now"].squeeze(0).cpu().numpy())
        all_pf.append(out["p_future"].squeeze(0).cpu().numpy())
        all_p.append(out["p"].squeeze(1).cpu().numpy().T)    # (4,1,T) -> (T,4)
        all_vad.append(out["vad"].squeeze(0).cpu().numpy())  # (1,T,2) -> (T,2)
        del chunk, out
    return {
        "p_bins": np.concatenate(all_p, axis=0),   # (T_50, 4) -- P(speaker0) per bin
        "p_now": np.concatenate(all_pn, axis=0),    # (T_50,)
        "p_future": np.concatenate(all_pf, axis=0), # (T_50,)
        "vad": np.concatenate(all_vad, axis=0),     # (T_50, 2)
    }


def load_stereo_audio(session_id, audio_dir, dataset="swb"):
    if dataset == "swb":
        path_a = audio_dir / f"{session_id}A.wav"
        path_b = audio_dir / f"{session_id}B.wav"
    else:
        path_a = audio_dir / f"{session_id}_ch0.wav"
        path_b = audio_dir / f"{session_id}_ch1.wav"
    if not path_a.exists() or not path_b.exists():
        return None
    audio_a, sr_a = sf.read(str(path_a), dtype="float32")
    audio_b, sr_b = sf.read(str(path_b), dtype="float32")
    if audio_a.ndim > 1: audio_a = audio_a[:, 0]
    if audio_b.ndim > 1: audio_b = audio_b[:, 0]
    min_len = min(len(audio_a), len(audio_b))
    t_a = torch.from_numpy(audio_a[:min_len]).unsqueeze(0)
    t_b = torch.from_numpy(audio_b[:min_len]).unsqueeze(0)
    if sr_a != VAP_SR:
        t_a = torchaudio.functional.resample(t_a, sr_a, VAP_SR)
    if sr_b != VAP_SR:
        t_b = torchaudio.functional.resample(t_b, sr_b, VAP_SR)
    min_len = min(t_a.shape[1], t_b.shape[1])
    return torch.stack([t_a[0, :min_len], t_b[0, :min_len]], dim=0)


# --- Event extraction (identical to agent_action_eval.py) ---

def find_speech_segments(vad, min_len=3):
    segments = []
    in_speech = False
    start = 0
    for t in range(len(vad)):
        if vad[t] > 0.5 and not in_speech:
            in_speech = True
            start = t
        elif vad[t] <= 0.5 and in_speech:
            in_speech = False
            if t - start >= min_len:
                segments.append((start, t))
    if in_speech and len(vad) - start >= min_len:
        segments.append((start, len(vad)))
    return segments


def frame_12_to_50(f12):
    return int(f12 * (VAP_HZ / OUR_HZ))


def extract_vap_at_frame(vap_out, frame_12, user_ch):
    """Extract 6 LR features + native scores at one 12.5Hz frame."""
    f50 = frame_12_to_50(frame_12)
    T50 = len(vap_out["p_now"])
    if f50 < 0 or f50 >= T50:
        return None, None
    agent_ch = 1 - user_ch

    # Average over small 50Hz window (+/-1 frame)
    s, e = max(0, f50 - 1), min(T50, f50 + 2)

    p_bins = vap_out["p_bins"][s:e].mean(axis=0)  # (4,)
    p_now_sp0 = float(np.mean(vap_out["p_now"][s:e]))
    p_fut_sp0 = float(np.mean(vap_out["p_future"][s:e]))
    vad_vals = vap_out["vad"][s:e].mean(axis=0)  # (2,)

    # Convert from P(speaker0) to P(user)/P(agent)
    if user_ch == 0:
        p_now_user = p_now_sp0
        p_now_agent = 1.0 - p_now_sp0
        p_fut_user = p_fut_sp0
        p_fut_agent = 1.0 - p_fut_sp0
        p_bins_agent = 1.0 - p_bins  # per-bin P(agent)
    else:
        p_now_user = 1.0 - p_now_sp0
        p_now_agent = p_now_sp0
        p_fut_user = 1.0 - p_fut_sp0
        p_fut_agent = p_fut_sp0
        p_bins_agent = p_bins

    lr_feats = [
        float(p_bins_agent[0]),  # p1_agent
        float(p_bins_agent[1]),  # p2_agent
        float(p_bins_agent[2]),  # p3_agent
        float(p_bins_agent[3]),  # p4_agent
        float(vad_vals[user_ch]),   # vad_user
        float(vad_vals[agent_ch]),  # vad_agent
    ]

    native_scores = {
        "p_now_agent": p_now_agent,
        "p_now_user": p_now_user,
        "p_fut_agent": p_fut_agent,
        "p_fut_user": p_fut_user,
    }
    return lr_feats, native_scores


def extract_all_events_vap(vad_user, vad_agent, vap_out, user_ch, T):
    """Extract 5-class events -- same logic as agent_action_eval.py."""
    LOOKAHEAD = 50
    HOLD_WINDOW = 25
    MIN_SPEECH = 4
    BC_THRESHOLD = 12
    MARGIN = 15

    lr_features, native_features, labels = [], [], []

    # Classes 0 & 1: start-talking / continue-listening
    user_segs = find_speech_segments(vad_user, min_len=MIN_SPEECH)
    for seg_start, seg_end in user_segs:
        if seg_end >= T - 5:
            continue
        is_shift, is_hold = False, False
        for dt in range(1, LOOKAHEAD + 1):
            ft = seg_end + dt
            if ft >= T:
                break
            if vad_agent[ft] > 0.5:
                is_shift = True
                break
            if dt <= HOLD_WINDOW and vad_user[ft] > 0.5:
                is_hold = True
                break
        if is_shift or is_hold:
            lr, nat = extract_vap_at_frame(vap_out, seg_end, user_ch)
            if lr is None:
                continue
            lr_features.append(lr)
            native_features.append(nat)
            labels.append(0 if is_shift else 1)

    # Classes 2 & 3: start-listening / continue-talking
    agent_ch = 1 - user_ch
    for active_vad, passive_vad, a_ch in [
        (vad_user, vad_agent, user_ch),
        (vad_agent, vad_user, agent_ch),
    ]:
        for t in range(1, T):
            if passive_vad[t] > 0.5 and passive_vad[t - 1] <= 0.5 and active_vad[t] > 0.5:
                onset_len = 0
                for dt in range(t, min(t + 60, T)):
                    if passive_vad[dt] > 0.5:
                        onset_len += 1
                    else:
                        break
                if onset_len < 2:
                    continue
                lr, nat = extract_vap_at_frame(vap_out, t, a_ch)
                if lr is None:
                    continue
                lr_features.append(lr)
                native_features.append(nat)
                if onset_len >= BC_THRESHOLD:
                    labels.append(2)  # start-listening
                else:
                    labels.append(3)  # continue-talking

    # Class 4: backchannel
    agent_segs = find_speech_segments(vad_agent, min_len=2)
    bc_frames = set()
    for seg_start, seg_end in agent_segs:
        if seg_end - seg_start >= BC_THRESHOLD:
            continue
        mid = (seg_start + seg_end) // 2
        if mid < 5 or mid >= T - 5:
            continue
        if vad_user[max(0, seg_start - 3): min(T, seg_end + 3)].mean() <= 0.5:
            continue
        eval_frame = max(0, seg_start - 2)
        lr, nat = extract_vap_at_frame(vap_out, eval_frame, user_ch)
        if lr is None:
            continue
        lr_features.append(lr)
        native_features.append(nat)
        labels.append(4)
        for f in range(seg_start - MARGIN, seg_end + MARGIN):
            bc_frames.add(f)

    # Negative samples for continue-listening (no-BC during user speech)
    user_only = [t for t in range(50, T - 50)
                 if vad_user[t] > 0.5 and vad_agent[t] <= 0.5 and t not in bc_frames]
    rng = np.random.RandomState(42)
    n_bc_pos = sum(1 for l in labels if l == 4)
    n_neg = min(n_bc_pos, len(user_only))
    if n_neg > 0 and user_only:
        for f in rng.choice(user_only, size=n_neg, replace=False):
            lr, nat = extract_vap_at_frame(vap_out, f, user_ch)
            if lr is None:
                continue
            lr_features.append(lr)
            native_features.append(nat)
            labels.append(1)

    return lr_features, native_features, labels


def extract_anticipation_events_vap(vad_user, vad_agent, vap_out, user_ch, T):
    """Extract anticipation events -- same logic as agent_action_eval.py."""
    MIN_SPEECH = 4
    LOOKAHEAD = 50
    HOLD_WINDOW = 25
    PRE_FRAMES = 12
    POST_FRAMES = 6

    events = []
    user_segs = find_speech_segments(vad_user, min_len=MIN_SPEECH)

    for seg_start, seg_end in user_segs:
        if seg_end >= T - POST_FRAMES - 5 or seg_end < PRE_FRAMES + 5:
            continue
        is_shift, is_hold = False, False
        for dt in range(1, LOOKAHEAD + 1):
            ft = seg_end + dt
            if ft >= T:
                break
            if vad_agent[ft] > 0.5:
                is_shift = True
                break
            if dt <= HOLD_WINDOW and vad_user[ft] > 0.5:
                is_hold = True
                break
        if not is_shift and not is_hold:
            continue

        label = 0 if is_shift else 1
        lr_at_offsets = {}
        native_at_offsets = {}
        for rel_f in range(-PRE_FRAMES, POST_FRAMES + 1):
            frame = seg_end + rel_f
            lr, nat = extract_vap_at_frame(vap_out, frame, user_ch)
            lr_at_offsets[rel_f] = lr if lr is not None else [float("nan")] * 6
            native_at_offsets[rel_f] = nat["p_now_agent"] if nat else float("nan")
        events.append({
            "label": label,
            "lr_at_offsets": lr_at_offsets,
            "native_at_offsets": native_at_offsets,
        })
    return events


# --- Processing pipeline ---

def load_sessions(split, processed_dir, splits_path):
    with open(splits_path) as f:
        split_map = json.load(f)["splits"]
    return sorted(sid for sid, sp in split_map.items()
                  if sp == split and (processed_dir / f"{sid}.npz").exists())


def process_sessions(model, sessions, device, label="",
                     audio_dir=None, processed_dir=None, dataset="swb"):
    all_lr, all_native, all_labels = [], [], []
    all_antic = []

    for i, sid in enumerate(sessions):
        npz = np.load(processed_dir / f"{sid}.npz", allow_pickle=True)
        vad0 = npz["vad_ch0"]
        vad1 = npz["vad_ch1"]
        T = len(vad0)

        stereo = load_stereo_audio(sid, audio_dir, dataset)
        if stereo is None:
            npz.close()
            continue

        vap_out = run_vap_inference(model, stereo, device)
        npz.close()
        del stereo
        torch.cuda.empty_cache()

        for user_ch, vad_u, vad_a in [(0, vad0, vad1), (1, vad1, vad0)]:
            lr, nat, lab = extract_all_events_vap(vad_u, vad_a, vap_out, user_ch, T)
            all_lr.extend(lr)
            all_native.extend(nat)
            all_labels.extend(lab)

            antic = extract_anticipation_events_vap(vad_u, vad_a, vap_out, user_ch, T)
            all_antic.extend(antic)

        if (i + 1) % 10 == 0 or (i + 1) == len(sessions):
            c = Counter(all_labels)
            print(f"  {label} [{i+1:3d}/{len(sessions)}]  "
                  f"ST={c.get(0,0)} CL={c.get(1,0)} SL={c.get(2,0)} "
                  f"CT={c.get(3,0)} BC={c.get(4,0)}  antic={len(all_antic)}")

    X = np.array(all_lr) if all_lr else np.empty((0, 6))
    y = np.array(all_labels)
    return X, all_native, y, all_antic


# --- Evaluation ---

def evaluate_native(native_features_test, y_test):
    """Evaluate VAP native scoring: per-class AUC + wF1-4/wF1-5."""
    from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score

    native_scores_per_class = {
        "start-talking":       [n["p_now_agent"] for n in native_features_test],
        "continue-listening":  [n["p_now_user"] for n in native_features_test],
        "start-listening":     [n["p_fut_user"] for n in native_features_test],
        "continue-talking":    [n["p_fut_agent"] for n in native_features_test],
        "backchannel":         None,
    }

    per_class_auc = {}
    for ci, cname in enumerate(CLASS_NAMES):
        scores = native_scores_per_class[cname]
        if scores is None:
            per_class_auc[cname] = float("nan")
            continue
        binary = (y_test == ci).astype(int)
        if binary.sum() == 0 or binary.sum() == len(binary):
            per_class_auc[cname] = float("nan")
            continue
        per_class_auc[cname] = float(roc_auc_score(binary, scores))

    # wF1 via argmax over native scores (BC gets score=0)
    all_scores = np.column_stack([
        native_scores_per_class["start-talking"],
        native_scores_per_class["continue-listening"],
        native_scores_per_class["start-listening"],
        native_scores_per_class["continue-talking"],
        np.zeros(len(y_test)),  # no BC score
    ])
    y_pred = np.argmax(all_scores, axis=1)

    wf1_5 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    # wF1-4: exclude BC events for fair comparison
    mask4 = y_test < 4
    if mask4.sum() > 0:
        wf1_4 = float(f1_score(y_test[mask4], y_pred[mask4], average="weighted", zero_division=0))
    else:
        wf1_4 = float("nan")

    return {
        "per_class_auc": per_class_auc,
        "wf1_5": wf1_5,
        "wf1_4": wf1_4,
    }


def evaluate_lr6(X_val, y_val, X_test, y_test):
    """Fit 5-class LR on 6 VAP features, evaluate on test."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import (f1_score, roc_auc_score,
                                 balanced_accuracy_score, confusion_matrix)

    scaler = StandardScaler()
    X_val_s = scaler.fit_transform(X_val)
    X_test_s = scaler.transform(X_test)

    lr = LogisticRegression(max_iter=2000, C=1.0, random_state=42, solver="lbfgs")
    lr.fit(X_val_s, y_val)

    y_pred = lr.predict(X_test_s)
    y_prob = lr.predict_proba(X_test_s)

    wf1_5 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    bacc = float(balanced_accuracy_score(y_test, y_pred))

    # wF1-4
    mask4 = y_test < 4
    if mask4.sum() > 0:
        wf1_4 = float(f1_score(y_test[mask4], y_pred[mask4], average="weighted", zero_division=0))
    else:
        wf1_4 = float("nan")

    per_class_f1 = {}
    per_class_auc = {}
    for ci, cname in enumerate(CLASS_NAMES):
        binary = (y_test == ci).astype(int)
        pf1 = f1_score(binary, (y_pred == ci).astype(int), zero_division=0)
        per_class_f1[cname] = float(pf1)
        if binary.sum() > 0 and binary.sum() < len(binary) and ci < y_prob.shape[1]:
            per_class_auc[cname] = float(roc_auc_score(binary, y_prob[:, ci]))
        else:
            per_class_auc[cname] = float("nan")

    coef_dict = {}
    for ci, cname in enumerate(CLASS_NAMES):
        if ci < lr.coef_.shape[0]:
            coef_dict[cname] = {fn: float(lr.coef_[ci, fi])
                                for fi, fn in enumerate(VAP_LR_FEATS)}

    return {
        "wf1_5": wf1_5,
        "wf1_4": wf1_4,
        "macro_f1": macro_f1,
        "balanced_acc": bacc,
        "per_class_f1": per_class_f1,
        "per_class_auc": per_class_auc,
        "coefficients": coef_dict,
        "confusion_matrix": confusion_matrix(y_test, y_pred,
                                             labels=list(range(5))).tolist(),
    }


def evaluate_anticipation(antic_val, antic_test):
    """Fit binary shift-vs-hold LR at t=0 on val, evaluate at all offsets on test."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import f1_score, roc_auc_score

    PRE, POST = 12, 6
    offsets = list(range(-PRE, POST + 1))

    # Fit LR-6 at t=0 on val
    X_t0_val = np.array([e["lr_at_offsets"][0] for e in antic_val])
    y_val = np.array([e["label"] for e in antic_val])
    y_val_bin = (y_val == 0).astype(int)  # 1=shift

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_t0_val)
    lr = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    lr.fit(X_scaled, y_val_bin)

    # Find best threshold on val
    probs_val = lr.predict_proba(X_scaled)[:, 1]
    best_t = 0.5
    best_f1 = 0.0
    for t in np.linspace(0.01, 0.99, 200):
        f = f1_score(y_val_bin, (probs_val >= t).astype(int), zero_division=0)
        if f > best_f1:
            best_f1 = f
            best_t = float(t)

    # Native threshold on val (p_now_agent)
    nat_t0_val = np.array([e["native_at_offsets"][0] for e in antic_val])
    best_nat_t = 0.5
    best_nat_f1 = 0.0
    for t in np.linspace(0.01, 0.99, 200):
        f = f1_score(y_val_bin, (nat_t0_val >= t).astype(int), zero_division=0)
        if f > best_nat_f1:
            best_nat_f1 = f
            best_nat_t = float(t)

    # Evaluate on test at each offset
    y_test = np.array([e["label"] for e in antic_test])
    y_test_bin = (y_test == 0).astype(int)

    results = {
        "n_events": len(antic_test),
        "n_shift": int(y_test_bin.sum()),
        "n_hold": int((1 - y_test_bin).sum()),
        "offsets_ms": [o * MS_PER_FRAME for o in offsets],
    }

    lr6_f1, lr6_auc, nat_f1, nat_auc = [], [], [], []

    for offset in offsets:
        # LR-6
        X_t = np.array([e["lr_at_offsets"][offset] for e in antic_test])
        X_clean = np.nan_to_num(X_t, nan=0.0)
        X_s = scaler.transform(X_clean)
        probs = lr.predict_proba(X_s)[:, 1]
        lr6_f1.append(float(f1_score(y_test_bin, (probs >= best_t).astype(int), zero_division=0)))
        try:
            lr6_auc.append(float(roc_auc_score(y_test_bin, probs)))
        except ValueError:
            lr6_auc.append(float("nan"))

        # Native (p_now_agent)
        nat_scores = np.array([e["native_at_offsets"][offset] for e in antic_test])
        nat_scores = np.nan_to_num(nat_scores, nan=0.5)
        nat_f1.append(float(f1_score(y_test_bin, (nat_scores >= best_nat_t).astype(int), zero_division=0)))
        try:
            nat_auc.append(float(roc_auc_score(y_test_bin, nat_scores)))
        except ValueError:
            nat_auc.append(float("nan"))

    results["lr6"] = {"f1": lr6_f1, "auc": lr6_auc}
    results["native"] = {"f1": nat_f1, "auc": nat_auc}
    return results


# --- Main ---

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dataset", default="swb", choices=["swb", "oto"],
                        help="Dataset: swb (Switchboard) or oto (otoSpeech)")
    parser.add_argument("--max_sessions", type=int, default=None)
    args = parser.parse_args()

    audio_dir, processed_dir, splits_path = get_data_paths(args.dataset)
    ds_label = "Switchboard" if args.dataset == "swb" else "otoSpeech"

    print("=" * 70)
    print(f"VAP Table 1 Evaluation -- 5-Class Agent Actions + Anticipation ({ds_label})")
    print("=" * 70)

    print("\nLoading VAP model...")
    model = load_vap_model(args.device)

    val_sessions = load_sessions("val", processed_dir, splits_path)
    test_sessions = load_sessions("test", processed_dir, splits_path)
    if args.max_sessions:
        val_sessions = val_sessions[:args.max_sessions]
        test_sessions = test_sessions[:args.max_sessions]

    print(f"\n  Dataset: {ds_label}")
    print(f"  Val: {len(val_sessions)} sessions, Test: {len(test_sessions)} sessions")

    print("\nProcessing val...")
    X_val, nat_val, y_val, antic_val = process_sessions(
        model, val_sessions, args.device, "val",
        audio_dir=audio_dir, processed_dir=processed_dir, dataset=args.dataset)

    print("\nProcessing test...")
    X_test, nat_test, y_test, antic_test = process_sessions(
        model, test_sessions, args.device, "test",
        audio_dir=audio_dir, processed_dir=processed_dir, dataset=args.dataset)

    # -- Evaluate --
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)

    c = Counter(y_test)
    print(f"\n  Test events: {len(y_test)}  " +
          "  ".join(f"{CLASS_NAMES[i]}={c.get(i,0)}" for i in range(5)))

    # Native
    print("\n  -- VAP (native) --")
    res_native = evaluate_native(nat_test, y_test)
    print(f"  wF1-4: {res_native['wf1_4']:.4f}    wF1-5: {res_native['wf1_5']:.4f}")
    print(f"  Per-class AUC:")
    for cname in CLASS_NAMES:
        v = res_native["per_class_auc"][cname]
        print(f"    {cname:<22s}: {v:.4f}" if not np.isnan(v) else f"    {cname:<22s}: N/A")

    # LR-6
    print("\n  -- VAP (LR-6) --")
    res_lr6 = evaluate_lr6(X_val, y_val, X_test, y_test)
    print(f"  wF1-4: {res_lr6['wf1_4']:.4f}    wF1-5: {res_lr6['wf1_5']:.4f}")
    print(f"  macro F1: {res_lr6['macro_f1']:.4f}    balanced acc: {res_lr6['balanced_acc']:.4f}")
    print(f"  Per-class AUC:")
    for cname in CLASS_NAMES:
        v = res_lr6["per_class_auc"][cname]
        print(f"    {cname:<22s}: {v:.4f}" if not np.isnan(v) else f"    {cname:<22s}: N/A")

    # Anticipation
    print("\n  -- Anticipation --")
    res_antic = evaluate_anticipation(antic_val, antic_test)
    print(f"  Events: {res_antic['n_events']} (shift={res_antic['n_shift']}, hold={res_antic['n_hold']})")
    print(f"\n  {'Offset':>10s}  {'Nat F1':>8s}  {'Nat AUC':>8s}  {'LR6 F1':>8s}  {'LR6 AUC':>8s}")
    print(f"  {'-'*10}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*8}")
    for ms, nf, na, lf, la in zip(res_antic["offsets_ms"],
                                   res_antic["native"]["f1"], res_antic["native"]["auc"],
                                   res_antic["lr6"]["f1"], res_antic["lr6"]["auc"]):
        if abs(ms) % 160 == 0 or ms == 0:
            print(f"  {ms:>+8.0f}ms  {nf:>8.3f}  {na:>8.3f}  {lf:>8.3f}  {la:>8.3f}")

    # Save
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "native": res_native,
        "lr6": res_lr6,
        "anticipation": res_antic,
        "class_names": CLASS_NAMES,
        "lr_features": VAP_LR_FEATS,
        "test_distribution": dict(Counter(int(x) for x in y_test)),
        "dataset": args.dataset,
    }
    out_path = OUTPUT_DIR / f"vap_table1_results_{args.dataset}.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, default=lambda x: None if isinstance(x, float) and np.isnan(x) else x)
    print(f"\n  Saved to {out_path}")


if __name__ == "__main__":
    main()
