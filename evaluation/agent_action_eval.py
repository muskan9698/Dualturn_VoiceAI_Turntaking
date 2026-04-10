"""
Agent Action Evaluation -- 5-class multinomial + anticipation tradeoff.

Part A: Single 5-class classifier for agent actions:
  0=start-talking, 1=continue-listening, 2=start-listening, 3=continue-talking, 4=backchannel
  Compares 3 feature subsets: FVAD (4 feats), Obvious (5 feats), LR-all (16 feats)

Part B: Anticipation speed-accuracy tradeoff:
  Binary shift-vs-hold at each time offset (-960ms to +480ms).
  Same 3 feature-subset comparisons.

Fit on val sessions, evaluate on test sessions.

Usage:
    cd <repo_root>
    python evaluation/agent_action_eval.py \
        --checkpoint checkpoints/stage2/model_A/best.pt
"""

import argparse
import json
import numpy as np
import torch
from pathlib import Path
from collections import Counter

REPO_ROOT = Path(__file__).resolve().parent.parent
FRAME_RATE = 12.5
CHUNK_FRAMES = 375
MS_PER_FRAME = 1000.0 / FRAME_RATE

SIGNAL_NAMES = [
    "eot_user", "eot_agent",
    "hold_user", "hold_agent",
    "bot_user", "bot_agent",
    "bc_user", "bc_agent",
    "vad_user", "vad_agent",
    "fvad_user_near", "fvad_user_far",
    "fvad_agent_near", "fvad_agent_far",
    "eot_minus_hold_user", "eot_minus_hold_agent",
]

CLASS_NAMES = [
    "start-talking",       # 0: shift -- agent should take the turn
    "continue-listening",  # 1: hold -- agent should keep listening
    "start-listening",     # 2: interruption -- agent should yield
    "continue-talking",    # 3: user BC during agent speech -- agent continues
    "backchannel",         # 4: agent produces a BC during user speech
]

# Feature subsets for the 3 comparisons
FEAT_SUBSETS = {
    "FVAD": ["fvad_user_near", "fvad_user_far", "fvad_agent_near", "fvad_agent_far"],
    "Obvious": ["eot_user", "hold_user", "bot_user", "bc_user", "bc_agent"],
    "Core-8": ["eot_user", "eot_agent", "hold_user", "hold_agent",
               "bot_user", "bot_agent", "bc_user", "bc_agent"],
    "LR-all": SIGNAL_NAMES,  # all 16
}


def get_data_paths(dataset="swb", data_dir=None):
    base = Path(data_dir) if data_dir else REPO_ROOT / "data"
    paths = {
        "swb": {
            "processed": base / "switchboard_processed_npy",
            "splits": base / "switchboard_splits.json",
        },
        "oto": {
            "processed": base / "otospeech_processed_npy",
            "splits": base / "splits.json",
        },
    }
    if dataset not in paths:
        raise ValueError(f"Unknown dataset '{dataset}', choose from: {list(paths)}")
    d = paths[dataset]
    return d["processed"], d["splits"]


def _subset_indices(subset_name):
    return [SIGNAL_NAMES.index(n) for n in FEAT_SUBSETS[subset_name]]


# --- Session data loading ---

class NpyDir:
    """Wraps a per-session directory of .npy files to look like an npz dict."""
    def __init__(self, path):
        self._path = Path(path)
        self._cache = {}

    def __contains__(self, key):
        return (self._path / f"{key}.npy").exists()

    def __getitem__(self, key):
        if key not in self._cache:
            self._cache[key] = np.load(str(self._path / f"{key}.npy"))
        return self._cache[key]

    def close(self):
        self._cache.clear()


def _session_exists(data_dir, sid):
    """Check if session data exists as .npz or per-session directory."""
    return (data_dir / f"{sid}.npz").exists() or (data_dir / sid).is_dir()


def _load_session(data_dir, sid):
    """Load session data from either a .npz file or a per-session npy directory."""
    npz_path = data_dir / f"{sid}.npz"
    if npz_path.exists():
        return np.load(str(npz_path), allow_pickle=True)
    npy_dir = data_dir / sid
    if npy_dir.is_dir():
        return NpyDir(npy_dir)
    return None


# --- Model loading & inference ---

def load_model(checkpoint_path, device="cuda"):
    from dualturn.model.model import TurnTakingModel
    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    mc = ckpt.get("config", {}).get("model", {})
    model = TurnTakingModel(
        qwen_model_name=mc.get("qwen_model_name", "Qwen/Qwen2.5-0.5B"),
        lora_r=mc.get("lora_r", 16), lora_alpha=mc.get("lora_alpha", 32),
        lora_dropout=mc.get("lora_dropout", 0.05),
        lora_target_modules=mc.get("lora_target_modules",
                                   ["q_proj", "k_proj", "v_proj", "o_proj",
                                    "gate_proj", "up_proj", "down_proj"]),
        depth_dim=mc.get("depth_dim", 512),
        probe_layer=mc.get("probe_layer", None),
        input_mode=mc.get("input_mode", "discrete"),
        mimi_feat_dim=mc.get("mimi_feat_dim", 512),
        use_audio_adapter=mc.get("use_audio_adapter", False),
        audio_adapter_heads=mc.get("audio_adapter_heads", 8),
        audio_adapter_ff_dim=mc.get("audio_adapter_ff_dim", 2048),
        audio_adapter_dropout=mc.get("audio_adapter_dropout", 0.1),
        backbone_type=mc.get("backbone_type", "qwen"),
        lstm_hidden_dim=mc.get("lstm_hidden_dim", 512),
        lstm_num_layers=mc.get("lstm_num_layers", 2),
        lstm_dropout=mc.get("lstm_dropout", 0.1),
        lstm_bidirectional=mc.get("lstm_bidirectional", True),
        transformer_num_layers=mc.get("transformer_num_layers", 10),
        transformer_num_heads=mc.get("transformer_num_heads", 14),
        transformer_ff_dim=mc.get("transformer_ff_dim", 3584),
        transformer_dropout=mc.get("transformer_dropout", 0.1),
        head_type=mc.get("head_type", "linear"),
        head_hidden_dim=mc.get("head_hidden_dim", 256),
        head_dropout=mc.get("head_dropout", 0.1),
        per_task_layer_attention=mc.get("per_task_layer_attention", False),
        per_codebook_heads=mc.get("per_codebook_heads", False),
    )
    is_merged = not any("lora" in k or "base_layer" in k
                        for k in ckpt["model_state_dict"].keys())
    if is_merged and mc.get("backbone_type", "qwen") not in ("lstm", "transformer"):
        model.backbone.merge_lora()
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if missing:
        print(f"  Warning: {len(missing)} missing keys: {missing[:5]}...")
    if unexpected:
        print(f"  Warning: {len(unexpected)} unexpected keys: {unexpected[:5]}...")
    model.to(device).half().eval()
    return model, mc.get("input_mode", "discrete")


@torch.no_grad()
def run_inference(model, npz_data, input_mode, device="cuda"):
    codes_ch0 = npz_data["codes_ch0"]
    codes_ch1 = npz_data["codes_ch1"]
    T = codes_ch0.shape[0]
    has_feat = input_mode == "continuous" and "mimi_feat_ch0" in npz_data
    results = {k: np.zeros((T, 2), dtype=np.float32) for k in ["eot", "hold", "bot", "bc", "vad"]}
    results["fvad"] = np.zeros((T, 8), dtype=np.float32)
    for i in range(0, T, CHUNK_FRAMES):
        j = min(i + CHUNK_FRAMES, T)
        if j - i < 10:
            continue
        ch0 = torch.from_numpy(codes_ch0[i:j].astype(np.int64)).unsqueeze(0).to(device)
        ch1 = torch.from_numpy(codes_ch1[i:j].astype(np.int64)).unsqueeze(0).to(device)
        kwargs = {}
        if has_feat:
            kwargs["mimi_feat_ch0"] = torch.from_numpy(
                npz_data["mimi_feat_ch0"][i:j].astype(np.float32)
            ).unsqueeze(0).to(device).half()
            kwargs["mimi_feat_ch1"] = torch.from_numpy(
                npz_data["mimi_feat_ch1"][i:j].astype(np.float32)
            ).unsqueeze(0).to(device).half()
        out = model(ch0, ch1, mode="inference", **kwargs)
        for key in ["eot", "hold", "bot", "bc", "vad"]:
            results[key][i:j] = out[f"{key}_probs"].squeeze(0).float().cpu().numpy()
        results["fvad"][i:j] = out["fvad_probs"].squeeze(0).float().cpu().numpy()
    return results


# --- Signal extraction ---

def extract_signals(preds, frame, user_ch, agent_ch, window=5):
    T = preds["eot"].shape[0]
    lo = max(0, frame - window)
    hi = min(T, frame + window + 1)

    def peak(key, ch):
        return float(preds[key][lo:hi, ch].max())

    def mean_val(key, ch):
        return float(preds[key][lo:hi, ch].mean())

    fvad = preds["fvad"][lo:hi]
    feats = {
        "eot_user": peak("eot", user_ch),
        "eot_agent": peak("eot", agent_ch),
        "hold_user": peak("hold", user_ch),
        "hold_agent": peak("hold", agent_ch),
        "bot_user": peak("bot", user_ch),
        "bot_agent": peak("bot", agent_ch),
        "bc_user": peak("bc", user_ch),
        "bc_agent": peak("bc", agent_ch),
        "vad_user": mean_val("vad", user_ch),
        "vad_agent": mean_val("vad", agent_ch),
        "fvad_user_near": float(fvad[:, user_ch * 4: user_ch * 4 + 2].max()),
        "fvad_user_far": float(fvad[:, user_ch * 4 + 2: user_ch * 4 + 4].max()),
        "fvad_agent_near": float(fvad[:, agent_ch * 4: agent_ch * 4 + 2].max()),
        "fvad_agent_far": float(fvad[:, agent_ch * 4 + 2: agent_ch * 4 + 4].max()),
        "eot_minus_hold_user": peak("eot", user_ch) - peak("hold", user_ch),
        "eot_minus_hold_agent": peak("eot", agent_ch) - peak("hold", agent_ch),
    }
    return [feats[n] for n in SIGNAL_NAMES]


def extract_signals_at_frame(preds, frame, user_ch, agent_ch):
    """Extract signals at exactly one frame (no windowing). For anticipation traces."""
    T = preds["eot"].shape[0]
    if frame < 0 or frame >= T:
        return [float("nan")] * len(SIGNAL_NAMES)
    feats = {
        "eot_user": float(preds["eot"][frame, user_ch]),
        "eot_agent": float(preds["eot"][frame, agent_ch]),
        "hold_user": float(preds["hold"][frame, user_ch]),
        "hold_agent": float(preds["hold"][frame, agent_ch]),
        "bot_user": float(preds["bot"][frame, user_ch]),
        "bot_agent": float(preds["bot"][frame, agent_ch]),
        "bc_user": float(preds["bc"][frame, user_ch]),
        "bc_agent": float(preds["bc"][frame, agent_ch]),
        "vad_user": float(preds["vad"][frame, user_ch]),
        "vad_agent": float(preds["vad"][frame, agent_ch]),
        "fvad_user_near": float(preds["fvad"][frame, user_ch * 4: user_ch * 4 + 2].max()),
        "fvad_user_far": float(preds["fvad"][frame, user_ch * 4 + 2: user_ch * 4 + 4].max()),
        "fvad_agent_near": float(preds["fvad"][frame, agent_ch * 4: agent_ch * 4 + 2].max()),
        "fvad_agent_far": float(preds["fvad"][frame, agent_ch * 4 + 2: agent_ch * 4 + 4].max()),
        "eot_minus_hold_user": float(preds["eot"][frame, user_ch]) - float(preds["hold"][frame, user_ch]),
        "eot_minus_hold_agent": float(preds["eot"][frame, agent_ch]) - float(preds["hold"][frame, agent_ch]),
    }
    return [feats[n] for n in SIGNAL_NAMES]


# --- Event extraction ---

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


def extract_all_events(vad_user, vad_agent, preds, user_ch, agent_ch, T):
    """
    Extract events for all 5 classes from one (user, agent) perspective.

    Returns: features (list of 16-dim vectors), labels (list of ints 0-4)
    """
    LOOKAHEAD = 50
    HOLD_WINDOW = 25
    MIN_SPEECH = 4
    BC_THRESHOLD = 12
    MARGIN = 15

    features, labels = [], []

    # -- Classes 0 & 1: start-talking / continue-listening at speech offsets --
    user_segs = find_speech_segments(vad_user, min_len=MIN_SPEECH)
    for seg_start, seg_end in user_segs:
        if seg_end >= T - 5:
            continue
        is_shift = False
        is_hold = False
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
        if is_shift:
            features.append(extract_signals(preds, seg_end, user_ch, agent_ch))
            labels.append(0)  # start-talking
        elif is_hold:
            features.append(extract_signals(preds, seg_end, user_ch, agent_ch))
            labels.append(1)  # continue-listening

    # -- Classes 2 & 3: start-listening / continue-talking at overlap onsets --
    for active_vad, passive_vad, active_ch, passive_ch in [
        (vad_user, vad_agent, user_ch, agent_ch),
        (vad_agent, vad_user, agent_ch, user_ch),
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
                if onset_len >= BC_THRESHOLD:
                    features.append(extract_signals(preds, t, active_ch, passive_ch))
                    labels.append(2)  # start-listening (interruption)
                else:
                    features.append(extract_signals(preds, t, active_ch, passive_ch))
                    labels.append(3)  # continue-talking (user BC)

    # -- Class 4: backchannel -- agent produces short vocalization during user speech --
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
        features.append(extract_signals(preds, eval_frame, user_ch, agent_ch))
        labels.append(4)  # backchannel
        for f in range(seg_start - MARGIN, seg_end + MARGIN):
            bc_frames.add(f)

    # Negative samples for class 1 (continue-listening during user-only speech, no BC)
    user_only = [t for t in range(50, T - 50)
                 if vad_user[t] > 0.5 and vad_agent[t] <= 0.5 and t not in bc_frames]
    rng = np.random.RandomState(42)
    n_bc_pos = sum(1 for l in labels if l == 4)
    n_neg = min(n_bc_pos, len(user_only))
    if n_neg > 0 and user_only:
        for f in rng.choice(user_only, size=n_neg, replace=False):
            features.append(extract_signals(preds, f, user_ch, agent_ch))
            labels.append(1)  # continue-listening (no-BC negative)

    return features, labels


def extract_anticipation_events(vad_user, vad_agent, preds, user_ch, agent_ch, T):
    """
    For anticipation: at each shift event, collect all 16 signals at each
    time offset from -PRE to +POST relative to speech offset.
    Also collect hold events for the binary shift-vs-hold classification.

    Returns: list of dicts with 'label' (0=shift, 1=hold) and 'signals_at_offsets'
             (dict mapping offset_frames -> 16-dim signal vector)
    """
    MIN_SPEECH = 4
    LOOKAHEAD = 50
    HOLD_WINDOW = 25
    PRE_FRAMES = 12   # -960ms
    POST_FRAMES = 6   # +480ms

    events = []
    user_segs = find_speech_segments(vad_user, min_len=MIN_SPEECH)

    for seg_start, seg_end in user_segs:
        if seg_end >= T - POST_FRAMES - 5 or seg_end < PRE_FRAMES + 5:
            continue

        is_shift = False
        is_hold = False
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
        signals_at_offsets = {}
        for rel_f in range(-PRE_FRAMES, POST_FRAMES + 1):
            frame = seg_end + rel_f
            signals_at_offsets[rel_f] = extract_signals_at_frame(preds, frame, user_ch, agent_ch)
        events.append({"label": label, "signals_at_offsets": signals_at_offsets})

    return events


# --- Processing pipeline ---

def process_sessions(model, input_mode, session_ids, device, label="",
                     data_dir=None):
    if data_dir is None:
        data_dir = DATASET_PATHS["swb"]["processed"]
    all_features, all_labels = [], []
    all_antic_events = []

    for si, sid in enumerate(session_ids):
        npz = _load_session(data_dir, sid)
        if npz is None:
            continue
        if input_mode == "continuous" and "mimi_feat_ch0" not in npz:
            npz.close()
            continue
        T = npz["codes_ch0"].shape[0]
        if T < 500:
            npz.close()
            continue

        preds = run_inference(model, npz, input_mode, device)
        vad0 = npz["vad_ch0"][:T].astype(np.float32)
        vad1 = npz["vad_ch1"][:T].astype(np.float32)
        npz.close()

        for user_ch, agent_ch, vad_u, vad_a in [(0, 1, vad0, vad1), (1, 0, vad1, vad0)]:
            f, l = extract_all_events(vad_u, vad_a, preds, user_ch, agent_ch, T)
            all_features.extend(f)
            all_labels.extend(l)

            antic = extract_anticipation_events(vad_u, vad_a, preds, user_ch, agent_ch, T)
            all_antic_events.extend(antic)

        if (si + 1) % 10 == 0 or si + 1 == len(session_ids):
            c = Counter(all_labels)
            print(f"  {label} [{si+1:3d}/{len(session_ids)}]  "
                  f"ST={c.get(0,0)} CL={c.get(1,0)} SL={c.get(2,0)} "
                  f"CT={c.get(3,0)} BC={c.get(4,0)}  antic={len(all_antic_events)}")

    X = np.array(all_features) if all_features else np.empty((0, len(SIGNAL_NAMES)))
    y = np.array(all_labels)
    return X, y, all_antic_events


# --- Part A: 5-class fitting & evaluation ---

def fit_5class(X_val, y_val):
    """Fit 3 multinomial LRs (one per feature subset) on val data."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    fitted = {}
    for subset_name, feat_names in FEAT_SUBSETS.items():
        idx = _subset_indices(subset_name)
        X_sub = X_val[:, idx]

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_sub)

        lr = LogisticRegression(
            max_iter=2000, C=1.0, random_state=42, solver="lbfgs",
            class_weight="balanced",
        )
        lr.fit(X_scaled, y_val)

        fitted[subset_name] = {
            "scaler": scaler,
            "lr": lr,
            "feat_idx": idx,
            "feat_names": feat_names,
        }
        train_acc = (lr.predict(X_scaled) == y_val).mean()
        print(f"  [FIT] {subset_name:>10} ({len(feat_names):2d} feats): train acc={train_acc:.4f}")

    return fitted


def evaluate_5class(X_test, y_test, fitted):
    """Evaluate all 3 fitted LRs on test data. Returns results dict."""
    from sklearn.metrics import (f1_score, classification_report,
                                 confusion_matrix, balanced_accuracy_score)

    results = {}
    for subset_name, fit in fitted.items():
        idx = fit["feat_idx"]
        X_sub = X_test[:, idx]
        X_scaled = fit["scaler"].transform(X_sub)

        y_pred = fit["lr"].predict(X_scaled)
        y_prob = fit["lr"].predict_proba(X_scaled)

        wf1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        bacc = balanced_accuracy_score(y_test, y_pred)

        per_class_f1 = f1_score(y_test, y_pred, average=None, zero_division=0)
        per_class_f1_dict = {CLASS_NAMES[i]: float(per_class_f1[i])
                             for i in range(len(CLASS_NAMES)) if i < len(per_class_f1)}

        # Per-class AUC (one-vs-rest)
        from sklearn.metrics import roc_auc_score
        per_class_auc = {}
        for ci, cname in enumerate(CLASS_NAMES):
            if ci >= y_prob.shape[1]:
                continue
            binary_true = (y_test == ci).astype(int)
            if binary_true.sum() == 0 or binary_true.sum() == len(binary_true):
                per_class_auc[cname] = float("nan")
                continue
            per_class_auc[cname] = roc_auc_score(binary_true, y_prob[:, ci])

        cm = confusion_matrix(y_test, y_pred, labels=list(range(len(CLASS_NAMES))))

        # LR coefficients for interpretability
        coef_dict = {}
        for ci, cname in enumerate(CLASS_NAMES):
            if ci >= fit["lr"].coef_.shape[0]:
                continue
            coef_dict[cname] = {fit["feat_names"][fi]: float(fit["lr"].coef_[ci, fi])
                                for fi in range(len(fit["feat_names"]))}

        results[subset_name] = {
            "weighted_f1": wf1,
            "macro_f1": macro_f1,
            "balanced_acc": bacc,
            "per_class_f1": per_class_f1_dict,
            "per_class_auc": per_class_auc,
            "confusion_matrix": cm.tolist(),
            "coefficients": coef_dict,
        }

    return results


# --- Part B: Anticipation tradeoff ---

def fit_anticipation(antic_events_val):
    """Fit 3 binary LRs (shift vs hold) at t=0 on val anticipation events."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    X_t0 = np.array([ev["signals_at_offsets"][0] for ev in antic_events_val])
    y = np.array([ev["label"] for ev in antic_events_val])

    fitted = {}
    for subset_name in FEAT_SUBSETS:
        idx = _subset_indices(subset_name)
        X_sub = X_t0[:, idx]
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_sub)
        lr = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
        lr.fit(X_scaled, y)

        # Find best threshold on val
        probs = lr.predict_proba(X_scaled)[:, 0]  # P(shift)
        best_t = _find_best_f1_threshold(probs, (y == 0).astype(int))

        fitted[subset_name] = {
            "scaler": scaler,
            "lr": lr,
            "feat_idx": idx,
            "threshold": best_t,
        }
        f1_at_t0 = _compute_f1(probs, (y == 0).astype(int), best_t)
        print(f"  [FIT-ANTIC] {subset_name:>10}: t=0 F1={f1_at_t0:.4f} (thresh={best_t:.3f})")

    return fitted


def _find_best_f1_threshold(scores, labels, n_steps=200):
    from sklearn.metrics import f1_score
    best_f1, best_t = 0.0, 0.5
    for t in np.linspace(0.01, 0.99, n_steps):
        preds = (scores >= t).astype(int)
        f1 = f1_score(labels, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = t
    return float(best_t)


def _compute_f1(scores, labels, threshold):
    from sklearn.metrics import f1_score
    preds = (scores >= threshold).astype(int)
    return f1_score(labels, preds, zero_division=0)


def evaluate_anticipation(antic_events_test, fitted_antic):
    """Evaluate shift-vs-hold at each time offset on test data."""
    from sklearn.metrics import f1_score, roc_auc_score

    PRE_FRAMES = 12
    POST_FRAMES = 6
    offsets = list(range(-PRE_FRAMES, POST_FRAMES + 1))
    y_all = np.array([ev["label"] for ev in antic_events_test])
    y_binary = (y_all == 0).astype(int)  # 1=shift, 0=hold

    results = {"n_events": len(antic_events_test),
               "n_shift": int((y_all == 0).sum()),
               "n_hold": int((y_all == 1).sum()),
               "offsets_ms": [o * MS_PER_FRAME for o in offsets]}

    for subset_name, fit in fitted_antic.items():
        idx = fit["feat_idx"]
        f1_curve = []
        auc_curve = []

        for offset in offsets:
            X_at_t = np.array([ev["signals_at_offsets"][offset] for ev in antic_events_test])
            X_sub = X_at_t[:, idx]

            # Handle NaNs (frames beyond recording bounds)
            nan_mask = np.isnan(X_sub).any(axis=1)
            if nan_mask.sum() > len(nan_mask) * 0.5:
                f1_curve.append(float("nan"))
                auc_curve.append(float("nan"))
                continue

            X_clean = np.nan_to_num(X_sub, nan=0.0)
            X_scaled = fit["scaler"].transform(X_clean)
            probs = fit["lr"].predict_proba(X_scaled)[:, 0]  # P(shift)

            f1_val = _compute_f1(probs, y_binary, fit["threshold"])
            try:
                auc_val = roc_auc_score(y_binary, probs)
            except ValueError:
                auc_val = float("nan")

            f1_curve.append(f1_val)
            auc_curve.append(auc_val)

        results[subset_name] = {"f1": f1_curve, "auc": auc_curve}

    return results


# --- Reporting ---

def print_results(results_5class, results_antic, X_test_shape, y_test):
    c = Counter(y_test)
    print("\n" + "=" * 80)
    print("  PART A: 5-Class Agent Action Classification (test set)")
    print("=" * 80)
    print(f"  Events: {len(y_test)}  "
          + "  ".join(f"{CLASS_NAMES[i]}={c.get(i,0)}" for i in range(5)))

    # Summary table
    print(f"\n  {'Metric':<25}", end="")
    for sn in FEAT_SUBSETS:
        n_feat = len(FEAT_SUBSETS[sn])
        print(f"  {sn+f' ({n_feat})':>15}", end="")
    print()
    print(f"  {'-'*25}" + f"  {'-'*15}" * 3)

    for metric_name in ["weighted_f1", "macro_f1", "balanced_acc"]:
        print(f"  {metric_name:<25}", end="")
        for sn in FEAT_SUBSETS:
            val = results_5class[sn][metric_name]
            print(f"  {val:>15.4f}", end="")
        print()

    # Per-class F1
    print(f"\n  Per-class F1:")
    print(f"  {'Class':<25}", end="")
    for sn in FEAT_SUBSETS:
        print(f"  {sn:>15}", end="")
    print()
    print(f"  {'-'*25}" + f"  {'-'*15}" * 3)
    for ci, cname in enumerate(CLASS_NAMES):
        print(f"  {cname:<25}", end="")
        for sn in FEAT_SUBSETS:
            val = results_5class[sn]["per_class_f1"].get(cname, float("nan"))
            print(f"  {val:>15.4f}", end="")
        print()

    # Per-class AUC
    print(f"\n  Per-class AUC (one-vs-rest):")
    print(f"  {'Class':<25}", end="")
    for sn in FEAT_SUBSETS:
        print(f"  {sn:>15}", end="")
    print()
    print(f"  {'-'*25}" + f"  {'-'*15}" * 3)
    for ci, cname in enumerate(CLASS_NAMES):
        print(f"  {cname:<25}", end="")
        for sn in FEAT_SUBSETS:
            val = results_5class[sn]["per_class_auc"].get(cname, float("nan"))
            if np.isnan(val):
                print(f"  {'N/A':>15}", end="")
            else:
                print(f"  {val:>15.4f}", end="")
        print()

    # LR-all coefficients (most interesting)
    if "LR-all" in results_5class:
        print(f"\n  LR-all coefficients (top 4 per class by |coef|):")
        for cname, coefs in results_5class["LR-all"]["coefficients"].items():
            sorted_c = sorted(coefs.items(), key=lambda x: -abs(x[1]))[:4]
            parts = [f"{'+'if v>0 else ''}{v:.2f}*{n}" for n, v in sorted_c]
            print(f"    {cname:<22} {', '.join(parts)}")

    # Part B: Anticipation
    print(f"\n\n{'=' * 80}")
    print("  PART B: Anticipation -- Shift vs Hold F1 at each time offset (test set)")
    print("=" * 80)
    print(f"  Events: {results_antic['n_events']} "
          f"(shift={results_antic['n_shift']}, hold={results_antic['n_hold']})")

    offsets_ms = results_antic["offsets_ms"]
    print(f"\n  {'Offset':>10}", end="")
    for sn in FEAT_SUBSETS:
        print(f"  {sn+' F1':>12}  {sn+' AUC':>12}", end="")
    print()
    print(f"  {'-'*10}" + f"  {'-'*12}  {'-'*12}" * 3)

    for i, oms in enumerate(offsets_ms):
        if i % 2 != 0 and abs(oms) > 100:
            continue  # skip odd rows for readability except near offset
        print(f"  {oms:>+8.0f}ms", end="")
        for sn in FEAT_SUBSETS:
            f1_val = results_antic[sn]["f1"][i]
            auc_val = results_antic[sn]["auc"][i]
            f1_str = f"{f1_val:.4f}" if not np.isnan(f1_val) else "N/A"
            auc_str = f"{auc_val:.4f}" if not np.isnan(auc_val) else "N/A"
            print(f"  {f1_str:>12}  {auc_str:>12}", end="")
        print()

    # Highlight key operating points
    print(f"\n  Key operating points (LR-all):")
    lr_f1 = results_antic["LR-all"]["f1"]
    lr_auc = results_antic["LR-all"]["auc"]
    for target_ms in [-800, -560, -400, -240, 0]:
        target_f = int(target_ms / MS_PER_FRAME)
        if target_f in range(-12, 7):
            idx = target_f + 12
            if idx < len(lr_f1) and not np.isnan(lr_f1[idx]):
                print(f"    at {target_ms:>+5.0f}ms:  F1={lr_f1[idx]:.4f}  AUC={lr_auc[idx]:.4f}")


def print_table1_row(results_5class, results_antic, X_test, y_test,
                     fitted_5class, label="Model"):
    """Print a single row matching Paper Table 1 format."""
    from sklearn.metrics import f1_score

    lr_all = results_5class["LR-all"]

    # wF1-4: weighted F1 over first 4 classes (exclude BC=4)
    fit = fitted_5class["LR-all"]
    X_sub = X_test[:, fit["feat_idx"]]
    X_scaled = fit["scaler"].transform(X_sub)
    y_pred = fit["lr"].predict(X_scaled)
    mask4 = y_test < 4
    wf1_4 = f1_score(y_test[mask4], y_pred[mask4], average="weighted", zero_division=0) if mask4.sum() > 0 else float("nan")

    # Anticipation AUC at specific offsets
    offsets_ms = results_antic["offsets_ms"]
    lr_all_auc = results_antic["LR-all"]["auc"]

    def auc_at(target_ms):
        for i, ms in enumerate(offsets_ms):
            if abs(ms - target_ms) < 1:
                return lr_all_auc[i]
        return float("nan")

    st  = lr_all["per_class_auc"].get("start-talking", float("nan"))
    cl  = lr_all["per_class_auc"].get("continue-listening", float("nan"))
    sl  = lr_all["per_class_auc"].get("start-listening", float("nan"))
    ct  = lr_all["per_class_auc"].get("continue-talking", float("nan"))
    bc  = lr_all["per_class_auc"].get("backchannel", float("nan"))
    wf5 = lr_all["weighted_f1"]
    a240 = auc_at(-240.0)
    a400 = auc_at(-400.0)

    def f(v):
        return f"{v:.3f}" if not np.isnan(v) else "--"

    print(f"\n\n{'=' * 100}")
    print("  PAPER TABLE 1 ROW")
    print(f"{'=' * 100}")
    print(f"| Model | Feats | ST AUC | CL AUC | SL AUC | CT AUC | BC AUC | wF1-4 | wF1-5 | Ant@-240 | Ant@-400 |")
    print(f"|-------|-------|--------|--------|--------|--------|--------|-------|-------|----------|----------|")
    print(f"| {label} | 16 | {f(st)} | {f(cl)} | {f(sl)} | {f(ct)} | {f(bc)} | {f(wf1_4)} | {f(wf5)} | {f(a240)} | {f(a400)} |")
    print(f"{'=' * 100}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", default="swb", choices=["swb", "oto"],
                        help="Dataset to evaluate on: swb (Switchboard) or oto (otoSpeech)")
    parser.add_argument("--max-val", type=int, default=100)
    parser.add_argument("--output-dir", default="results/agent_action_eval")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_dir, splits_path = get_data_paths(args.dataset)
    ds_label = "Switchboard" if args.dataset == "swb" else "otoSpeech"

    print("=" * 80)
    print(f"  Agent Action Evaluation -- 5-Class + Anticipation Tradeoff ({ds_label})")
    print("=" * 80)

    model, input_mode = load_model(args.checkpoint, args.device)

    with open(splits_path) as f:
        splits_data = json.load(f)
    val_ids = [s for s, sp in splits_data["splits"].items() if sp == "val"][:args.max_val]
    test_ids = [s for s, sp in splits_data["splits"].items() if sp == "test"]

    print(f"\n  Dataset:       {ds_label}")
    print(f"  Val sessions:  {len(val_ids)}")
    print(f"  Test sessions: {len(test_ids)}")

    # Step 1: process val
    print(f"\n{'-' * 80}")
    print("  STEP 1: Processing VAL sessions")
    print(f"{'-' * 80}")
    X_val, y_val, antic_val = process_sessions(model, input_mode, val_ids,
                                               args.device, label="VAL",
                                               data_dir=data_dir)
    print(f"\n  Val totals: {len(y_val)} events, {len(antic_val)} anticipation events")
    print(f"  Class distribution: {dict(Counter(y_val))}")

    # Step 2: fit on val
    print(f"\n{'-' * 80}")
    print("  STEP 2: Fitting 5-class LRs on VAL")
    print(f"{'-' * 80}")
    fitted_5class = fit_5class(X_val, y_val)

    print(f"\n  Fitting anticipation LRs on VAL")
    fitted_antic = fit_anticipation(antic_val)

    # Step 3: process test
    print(f"\n{'-' * 80}")
    print("  STEP 3: Processing TEST sessions")
    print(f"{'-' * 80}")
    X_test, y_test, antic_test = process_sessions(model, input_mode, test_ids,
                                                   args.device, label="TEST",
                                                   data_dir=data_dir)
    print(f"\n  Test totals: {len(y_test)} events, {len(antic_test)} anticipation events")
    print(f"  Class distribution: {dict(Counter(y_test))}")

    # Step 4: evaluate
    print(f"\n{'-' * 80}")
    print("  STEP 4: Evaluating on TEST")
    print(f"{'-' * 80}")
    results_5class = evaluate_5class(X_test, y_test, fitted_5class)
    results_antic = evaluate_anticipation(antic_test, fitted_antic)

    # Step 5: report
    print_results(results_5class, results_antic, X_test.shape, y_test)

    # Step 6: Table 1 row
    print_table1_row(results_5class, results_antic, X_test, y_test, fitted_5class,
                     label=Path(args.checkpoint).parent.name)

    # Save
    def make_serializable(obj):
        if isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [make_serializable(x) for x in obj]
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    save_data = {
        "part_a_5class": make_serializable(results_5class),
        "part_b_anticipation": make_serializable(results_antic),
        "class_names": CLASS_NAMES,
        "feature_subsets": {k: v for k, v in FEAT_SUBSETS.items()},
        "test_class_distribution": dict(Counter(int(x) for x in y_test)),
        "dataset": args.dataset,
    }
    out_name = f"results_{args.dataset}.json"
    with open(out_dir / out_name, "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"\n  Saved to {out_dir}/{out_name}")


if __name__ == "__main__":
    main()
