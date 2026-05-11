"""
PyTorch Dataset for otoSpeech / Switchboard Mimi-encoded conversations.

Features:
  - Windowed access with configurable hop
  - Channel swap augmentation (50% probability, training only)
  - Multi-event stratified sampling (balanced across EOT/HOLD/BOT/BC)
  - Per-epoch resampling for training diversity
  - Multi-dataset support (otoSpeech + Switchboard)
  - Context-aware labels: EOT, HOLD, BOT, BC (v3)
"""

import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = REPO_ROOT / "data" / "otospeech_processed_npy"
SPLITS_PATH = REPO_ROOT / "data" / "splits.json"
METADATA_PATH = REPO_ROOT / "data" / "otospeech_metadata.json"

MIMI_FRAME_RATE = 12.5  # Hz
EVENT_TYPES = ["eot", "hold", "bot", "bc"]


class OtoSpeechDataset(Dataset):
    """
    PyTorch Dataset yielding fixed-length windows from Mimi-encoded conversations.

    Supports stratified multi-event sampling: collects event frames for all
    event types (EOT, HOLD, BOT, BC) and samples a balanced budget from each
    per epoch, so no single event type dominates training.
    """

    def __init__(
        self,
        split: str = "train",
        window_frames: int = 125,
        hop_frames: int = None,
        augment: bool = None,
        soft_labels: bool = True,
        sigma_before: float = 3.0,
        sigma_after: float = 1.0,
        dynamic_window_sampling: bool = False,
        processed_dir: str = None,
        splits_path: str = None,
        metadata_path: str = None,
        label_mode: str = "start_end",
        use_mimi_features: bool = False,
        event_label_width: int = 1,
        extra_datasets: list = None,
        eot_only: bool = False,
    ):
        """
        Args:
            split: "train", "val", or "test"
            window_frames: window size in Mimi frames (125 = 10s)
            hop_frames: hop between windows. Default: 25 (train), 125 (val/test)
            augment: channel swap augmentation. Default: True for train, False otherwise
            soft_labels: apply asymmetric Gaussian smoothing to labels
            sigma_before: Gaussian sigma for frames before event (in frames)
            sigma_after: Gaussian sigma for frames after event (in frames)
            dynamic_window_sampling: if True, use multi-event stratified sampling
            label_mode: "shift" (legacy shift labels) or "start_end" (new start/end labels)
            extra_datasets: list of dicts with keys {processed_dir, splits_path, metadata_path}
                           for additional datasets (e.g. Switchboard)
            eot_only: if True, filter training windows to only those containing >=1 EOT event.
                      Mutually exclusive with dynamic_window_sampling.
        """
        super().__init__()
        self.split = split
        self.window_frames = window_frames
        self.soft_labels = soft_labels
        self.sigma_before = sigma_before
        self.sigma_after = sigma_after
        self.dynamic_window_sampling = dynamic_window_sampling
        self.eot_only = eot_only
        self.label_mode = label_mode
        self.use_mimi_features = use_mimi_features
        self.event_label_width = event_label_width

        if hop_frames is None:
            self.hop_frames = 25 if split == "train" else window_frames
        else:
            self.hop_frames = hop_frames

        if augment is None:
            self.augment = (split == "train")
        else:
            self.augment = augment

        self.conversations = []
        self.window_indices = []
        self.has_shift_flags = []
        self.redacted_frames_map = {}

        # Per-event-type frame pools for stratified sampling
        # Each entry: (conv_idx, frame_pos)
        self.event_pools = {et: [] for et in EVENT_TYPES}

        # Load primary dataset
        primary_dir = Path(processed_dir) if processed_dir else PROCESSED_DIR
        primary_splits = Path(splits_path) if splits_path else SPLITS_PATH
        primary_meta = Path(metadata_path) if metadata_path else METADATA_PATH
        self._load_dataset(primary_dir, primary_splits, primary_meta)

        # Load extra datasets (e.g. Switchboard)
        if extra_datasets:
            for ds_cfg in extra_datasets:
                self._load_dataset(
                    Path(ds_cfg["processed_dir"]),
                    Path(ds_cfg["splits_path"]),
                    Path(ds_cfg.get("metadata_path", "/dev/null")),
                )

        # Build initial window indices
        if dynamic_window_sampling and split == "train":
            self._build_stratified_windows()
        else:
            # Static windows already built in _load_dataset
            pass

        self.has_shift_flags = np.array(self.has_shift_flags, dtype=bool)

        # EOT-only filter: keep only windows that contain at least 1 EOT event.
        # Within each kept window most frames are still EOT=0, so the model sees
        # both positives and negatives — just in guaranteed EOT-rich context.
        if eot_only and split == "train":
            keep = self.has_shift_flags
            self.window_indices = [w for w, k in zip(self.window_indices, keep) if k]
            self.has_shift_flags = np.ones(len(self.window_indices), dtype=bool)
            print(f"  [{split}] eot_only: kept {len(self.window_indices)} / {len(keep)} windows "
                  f"({len(self.window_indices)/len(keep)*100:.1f}% contain EOT)")

        n_with_shift = self.has_shift_flags.sum()
        n_total = len(self.window_indices)
        pct = n_with_shift / n_total * 100 if n_total > 0 else 0
        print(f"  [{split}] {len(self.conversations)} conversations, "
              f"{n_total} windows, "
              f"{n_with_shift} ({pct:.1f}%) contain events")

        if dynamic_window_sampling and split == "train":
            pool_sizes = {et: len(pool) for et, pool in self.event_pools.items()}
            print(f"  [{split}] Event pools: {pool_sizes}")

    def _load_dataset(self, processed_dir, splits_path, metadata_path):
        """Load conversations from one dataset directory."""
        with open(splits_path) as f:
            splits_data = json.load(f)
        split_map = splits_data["splits"]

        redacted_map = {}
        if metadata_path.exists() and metadata_path.stat().st_size > 0:
            try:
                with open(metadata_path) as f:
                    meta = json.load(f)
                for s in meta.get("sessions", []):
                    if s.get("redacted_segments"):
                        redacted_map[s["session_id"]] = [
                            (seg["start_sec"], seg["end_sec"])
                            for seg in s["redacted_segments"]
                        ]
            except (json.JSONDecodeError, KeyError):
                pass

        session_ids = [sid for sid, sp in split_map.items() if sp == self.split]
        missing = 0
        for sid in sorted(session_ids):
            session_dir = processed_dir / sid
            if not session_dir.exists() or not (session_dir / "metadata.json").exists():
                missing += 1
                continue

            conv_idx = len(self.conversations)

            def _load(key):
                p = session_dir / f"{key}.npy"
                return np.load(p) if p.exists() else None

            codes_ch0 = _load("codes_ch0")
            if codes_ch0 is None:
                missing += 1
                continue
            T = codes_ch0.shape[0]

            with open(session_dir / "metadata.json") as f:
                meta = json.load(f)

            redacted_frames = set()
            for start_sec, end_sec in redacted_map.get(sid, []):
                f_start = int(start_sec * MIMI_FRAME_RATE)
                f_end = int(end_sec * MIMI_FRAME_RATE) + 1
                for f in range(max(0, f_start), min(T, f_end)):
                    redacted_frames.add(f)
            self.redacted_frames_map[conv_idx] = redacted_frames

            conv_data = {
                "codes_ch0": codes_ch0,
                "codes_ch1": _load("codes_ch1"),
                "session_id": meta["session_id"],
                "duration_s": float(meta["duration_s"]),
                "T": T,
            }

            vad_ch0 = _load("vad_ch0")
            if vad_ch0 is not None:
                conv_data["vad_ch0"] = vad_ch0
                conv_data["vad_ch1"] = _load("vad_ch1")

            # Context-aware labels (eot/hold/bot/bc) — stored directly in session dir
            for label in EVENT_TYPES:
                k0, k1 = f"{label}_ch0", f"{label}_ch1"
                arr = _load(k0)
                if arr is not None:
                    conv_data[k0] = arr
                    conv_data[k1] = _load(k1)

            # Legacy labels (shift/start/end)
            for label in ["shift", "start", "end"]:
                k0 = f"{label}_ch0"
                arr = _load(k0)
                if arr is not None:
                    conv_data[k0] = arr
                    conv_data[f"{label}_ch1"] = _load(f"{label}_ch1")

            if self.use_mimi_features and (session_dir / "mimi_feat_ch0.npy").exists():
                conv_data["_mimi_feat_ch0"] = np.load(str(session_dir / "mimi_feat_ch0.npy"), mmap_mode="r")
                conv_data["_mimi_feat_ch1"] = np.load(str(session_dir / "mimi_feat_ch1.npy"), mmap_mode="r")
                conv_data["_has_mimi_feat"] = True

            self.conversations.append(conv_data)

            # Collect event frames for stratified sampling
            if self.dynamic_window_sampling and self.split == "train":
                for et in EVENT_TYPES:
                    k0 = f"{et}_ch0"
                    k1 = f"{et}_ch1"
                    if k0 in conv_data:
                        for frame in np.where(conv_data[k0] > 0)[0]:
                            if frame not in redacted_frames:
                                self.event_pools[et].append((conv_idx, int(frame)))
                        for frame in np.where(conv_data[k1] > 0)[0]:
                            if frame not in redacted_frames:
                                self.event_pools[et].append((conv_idx, int(frame)))
            else:
                # Static windowing for val/test
                if "eot_ch0" in conv_data:
                    event_ch0, event_ch1 = conv_data["eot_ch0"], conv_data["eot_ch1"]
                elif "end_ch0" in conv_data:
                    event_ch0, event_ch1 = conv_data["end_ch0"], conv_data["end_ch1"]
                elif "shift_ch0" in conv_data:
                    event_ch0, event_ch1 = conv_data["shift_ch0"], conv_data["shift_ch1"]
                else:
                    event_ch0 = event_ch1 = np.zeros(T, dtype=np.int8)

                start = 0
                while start + self.window_frames <= T:
                    window_frames_set = set(range(start, start + self.window_frames))
                    if not window_frames_set & redacted_frames:
                        s0 = event_ch0[start:start + self.window_frames]
                        s1 = event_ch1[start:start + self.window_frames]
                        has_shift = bool(s0.any() or s1.any())
                        self.window_indices.append((conv_idx, start))
                        self.has_shift_flags.append(has_shift)
                    start += self.hop_frames

        if missing > 0:
            print(f"  [{self.split}] Warning: {missing} sessions not yet processed, skipped")

    def _build_stratified_windows(self):
        """
        Build balanced window indices from per-event-type pools.

        Samples equal budget from each event type so no type dominates.
        Called at init and can be called again via resample_epoch().
        """
        self.window_indices = []
        self.has_shift_flags = []

        non_empty = {et: pool for et, pool in self.event_pools.items() if len(pool) > 0}
        if not non_empty:
            return

        budget = min(len(pool) for pool in non_empty.values())

        for et in EVENT_TYPES:
            pool = self.event_pools[et]
            if not pool:
                continue
            indices = np.random.choice(len(pool), size=budget, replace=len(pool) < budget)
            for i in indices:
                self.window_indices.append(pool[i])
                self.has_shift_flags.append(True)

        # Shuffle so event types are interleaved
        combined = list(zip(self.window_indices, self.has_shift_flags))
        np.random.shuffle(combined)
        self.window_indices, self.has_shift_flags = zip(*combined) if combined else ([], [])
        self.window_indices = list(self.window_indices)
        self.has_shift_flags = list(self.has_shift_flags)

    def resample_epoch(self):
        """Rebuild stratified windows with fresh random samples. Call before each epoch."""
        if not self.dynamic_window_sampling or self.split != "train":
            return
        self._build_stratified_windows()
        self.has_shift_flags = np.array(self.has_shift_flags, dtype=bool)

    def __len__(self):
        return len(self.window_indices)

    def __getitem__(self, idx):
        conv_idx, frame_pos = self.window_indices[idx]
        conv = self.conversations[conv_idx]

        if self.dynamic_window_sampling and self.split == "train":
            shift_frame = frame_pos
            T = conv["T"]
            min_start = max(0, shift_frame - self.window_frames + 1)
            max_start = min(shift_frame, T - self.window_frames)
            if min_start <= max_start:
                start = np.random.randint(min_start, max_start + 1)
            else:
                start = shift_frame
        else:
            start = frame_pos

        end = start + self.window_frames
        start = max(0, start)
        end = min(conv["T"], end)

        actual_len = end - start
        W = self.window_frames
        codes_ch0 = np.zeros((W, 8), dtype=np.int64)
        codes_ch1 = np.zeros((W, 8), dtype=np.int64)
        vad_ch0 = np.zeros(W, dtype=np.float32)
        vad_ch1 = np.zeros(W, dtype=np.float32)

        label_names = EVENT_TYPES
        labels = {}
        for name in label_names:
            labels[f"{name}_ch0"] = np.zeros(W, dtype=np.float32)
            labels[f"{name}_ch1"] = np.zeros(W, dtype=np.float32)

        has_mimi_feat = conv.get("_has_mimi_feat", False)

        if self.use_mimi_features:
            feat_ch0 = np.zeros((W, 512), dtype=np.float32)
            feat_ch1 = np.zeros((W, 512), dtype=np.float32)

        if actual_len > 0:
            codes_ch0[:actual_len] = conv["codes_ch0"][start:end].astype(np.int64)
            codes_ch1[:actual_len] = conv["codes_ch1"][start:end].astype(np.int64)
            if "vad_ch0" in conv:
                vad_ch0[:actual_len] = conv["vad_ch0"][start:end].astype(np.float32)
                vad_ch1[:actual_len] = conv["vad_ch1"][start:end].astype(np.float32)
            for name in label_names:
                for ch in ["ch0", "ch1"]:
                    key = f"{name}_{ch}"
                    if key in conv:
                        labels[key][:actual_len] = conv[key][start:end].astype(np.float32)
            if has_mimi_feat:
                feat_ch0[:actual_len] = conv["_mimi_feat_ch0"][start:end].astype(np.float32)
                feat_ch1[:actual_len] = conv["_mimi_feat_ch1"][start:end].astype(np.float32)

        has_shift = self.has_shift_flags[idx] if idx < len(self.has_shift_flags) else False

        # Channel swap augmentation
        do_swap = self.augment and torch.rand(1).item() < 0.5
        if do_swap:
            codes_ch0, codes_ch1 = codes_ch1, codes_ch0
            vad_ch0, vad_ch1 = vad_ch1, vad_ch0
            for name in label_names:
                labels[f"{name}_ch0"], labels[f"{name}_ch1"] = labels[f"{name}_ch1"], labels[f"{name}_ch0"]
            if self.use_mimi_features:
                feat_ch0, feat_ch1 = feat_ch1, feat_ch0

        # Widen sparse event labels, then clip to same-channel speech frames
        if self.event_label_width > 1:
            vad_masks = {
                "ch0": (vad_ch0 > 0.5).astype(np.float32),
                "ch1": (vad_ch1 > 0.5).astype(np.float32),
            }
            for ch in ["ch0", "ch1"]:
                labels[f"eot_{ch}"] = self._widen_labels(labels[f"eot_{ch}"], self.event_label_width, "backward") * vad_masks[ch]
                labels[f"hold_{ch}"] = self._widen_labels(labels[f"hold_{ch}"], self.event_label_width, "backward") * vad_masks[ch]
                labels[f"bot_{ch}"] = self._widen_labels(labels[f"bot_{ch}"], self.event_label_width, "forward") * vad_masks[ch]

        if self.soft_labels:
            for name in ["eot", "hold", "bot"]:
                for ch in ["ch0", "ch1"]:
                    key = f"{name}_{ch}"
                    if labels[key].any():
                        labels[key] = self._apply_soft_labels(labels[key])

        result = {
            "codes_ch0": torch.from_numpy(codes_ch0),
            "codes_ch1": torch.from_numpy(codes_ch1),
            "vad_ch0": torch.from_numpy(vad_ch0),
            "vad_ch1": torch.from_numpy(vad_ch1),
            "has_shift": has_shift,
        }
        for key, arr in labels.items():
            result[key] = torch.from_numpy(arr)

        if self.use_mimi_features:
            result["mimi_feat_ch0"] = torch.from_numpy(feat_ch0)
            result["mimi_feat_ch1"] = torch.from_numpy(feat_ch1)

        return result

    @staticmethod
    def _widen_labels(labels, width, direction):
        """Dilate binary event labels by `width` frames in the given direction.
        'backward' for EOT/HOLD (spread into preceding speech),
        'forward' for BOT (spread into following speech).
        """
        if width <= 1 or not labels.any():
            return labels
        widened = labels.copy()
        for shift in range(1, width):
            if direction == "backward":
                widened[:-shift] = np.maximum(widened[:-shift], labels[shift:])
            else:
                widened[shift:] = np.maximum(widened[shift:], labels[:-shift])
        return widened

    def _apply_soft_labels(self, hard_labels):
        """
        Apply asymmetric Gaussian smoothing around shift events.
        sigma_before=3 frames (240ms): model should start predicting early
        sigma_after=1 frame (80ms): sharp drop-off after the event
        """
        if not hard_labels.any():
            return hard_labels

        shift_positions = np.where(hard_labels > 0)[0]
        soft = np.zeros_like(hard_labels)
        W = len(hard_labels)

        for pos in shift_positions:
            x = np.arange(W, dtype=np.float32) - pos
            gauss = np.where(
                x <= 0,
                np.exp(-0.5 * (x / self.sigma_before) ** 2),
                np.exp(-0.5 * (x / self.sigma_after) ** 2),
            )
            soft = np.maximum(soft, gauss)

        soft = np.clip(soft, 0.0, 1.0).astype(np.float32)
        return soft

    def get_balanced_sampler(self, shift_oversample_ratio=3.0):
        """
        Create a WeightedRandomSampler that oversamples windows with shifts.

        With ratio=3.0: shift windows are 3x more likely to be sampled.
        """
        weights = np.ones(len(self), dtype=np.float64)
        weights[self.has_shift_flags] = shift_oversample_ratio
        return WeightedRandomSampler(
            weights=weights,
            num_samples=len(self),
            replacement=True,
        )


def create_dataloader(
    split: str = "train",
    batch_size: int = 16,
    num_workers: int = 4,
    balanced: bool = False,
    **dataset_kwargs,
):
    """Convenience function to create a DataLoader."""
    ds = OtoSpeechDataset(split=split, **dataset_kwargs)

    sampler = None
    shuffle = (split == "train")
    if balanced and split == "train":
        sampler = ds.get_balanced_sampler()
        shuffle = False

    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(split == "train"),
    )
