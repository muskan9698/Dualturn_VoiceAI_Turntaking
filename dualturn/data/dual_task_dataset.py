"""
Datasets and data utilities for dual-task (audio + ASR) training.

SWBDualTaskDataset: Switchboard with audio features, codes, AND tokenized transcripts.
    - Uses continuous Mimi features as input
    - Returns tokenized transcript with speaker tags and separator
    - Supports channel swap augmentation (swaps speaker tags too)

For otoSpeech (audio-only), reuse the existing OtoSpeechDataset with use_mimi_features=True.
"""

import json
import re
import bisect
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from pathlib import Path
from typing import List, Optional, Tuple
from dataclasses import dataclass
from scipy.ndimage import gaussian_filter1d
from transformers import AutoTokenizer

from dualturn.data.switchboard_utils import load_session_words, Word

REPO_ROOT = Path(__file__).resolve().parents[2]
SWB_PROCESSED_DIR = REPO_ROOT / "data" / "switchboard_processed_npy"
SWB_SPLITS_PATH = REPO_ROOT / "data" / "switchboard_splits.json"

MIMI_FRAME_RATE = 12.5
WINDOW_FRAMES = 375  # 30s
SEPARATOR_TEXT = "Transcript: "
MAX_TEXT_TOKENS = 512  # safety limit


def _format_transcript(words: List[Word], do_swap: bool = False) -> str:
    """
    Format words into a transcript string with speaker tags.

    Words must be pre-sorted by end time. Inserts [A]/[B] tags at speaker changes.
    If do_swap, [A]/[B] are swapped (for channel swap augmentation).
    """
    if not words:
        return ""

    tag_map = {0: "[A]", 1: "[B]"} if not do_swap else {0: "[B]", 1: "[A]"}

    parts = []
    current_speaker = None
    for w in words:
        if w.channel != current_speaker:
            current_speaker = w.channel
            parts.append(tag_map[current_speaker])
        parts.append(w.text)

    return " ".join(parts)


class SWBDualTaskDataset(Dataset):
    """
    Switchboard dataset for dual-task Stage 2 training.

    Each sample returns:
      - mimi_feat_ch0/ch1: [T, 512] continuous Mimi features
      - codes_ch0/ch1: [T, 8] discrete codes for depth predictor
      - vad_ch0/ch1: [T] VAD labels
      - text_input_ids: [T_text] tokenized separator + transcript + EOS
      - text_labels: [T_text] same but -100 for separator positions
      - seq_length: total sequence length (for length bucketing)
    """

    def __init__(
        self,
        split: str = "train",
        window_frames: int = WINDOW_FRAMES,
        hop_frames: int = None,
        augment: bool = None,
        soft_labels: bool = True,
        sigma_before: float = 3.0,
        sigma_after: float = 1.0,
        tokenizer_name: str = "Qwen/Qwen2.5-0.5B",
        max_text_tokens: int = MAX_TEXT_TOKENS,
        processed_dir: str = None,
        splits_path: str = None,
    ):
        super().__init__()
        self.split = split
        self.window_frames = window_frames
        self.soft_labels = soft_labels
        self.sigma_before = sigma_before
        self.sigma_after = sigma_after
        self.max_text_tokens = max_text_tokens

        swb_processed = Path(processed_dir) if processed_dir else SWB_PROCESSED_DIR
        swb_splits = Path(splits_path) if splits_path else SWB_SPLITS_PATH

        if hop_frames is None:
            self.hop_frames = 75 if split == "train" else window_frames
        else:
            self.hop_frames = hop_frames

        if augment is None:
            self.augment = (split == "train")
        else:
            self.augment = augment

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.eos_token_id = self.tokenizer.eos_token_id

        sep_enc = self.tokenizer(SEPARATOR_TEXT, add_special_tokens=False)
        self.sep_token_ids = sep_enc["input_ids"]
        self.num_sep_tokens = len(self.sep_token_ids)
        print(f"  Separator '{SEPARATOR_TEXT}' -> {self.num_sep_tokens} tokens")

        with open(swb_splits) as f:
            splits_data = json.load(f)
        split_map = splits_data["splits"]
        session_ids = sorted([sid for sid, sp in split_map.items() if sp == split])

        self.conversations = []
        self.session_words = {}  # session_id -> sorted list of Word objects
        self.window_indices = []  # (conv_idx, start_frame)
        self.approx_text_lengths = []  # approximate text token count per window

        missing_npz = 0
        missing_transcript = 0
        for sid in session_ids:
            session_dir = swb_processed / sid
            if not session_dir.exists() or not (session_dir / "mimi_feat_ch0.npy").exists():
                missing_npz += 1
                continue

            try:
                all_words, _ = load_session_words(sid)
            except FileNotFoundError:
                missing_transcript += 1
                continue

            conv_idx = len(self.conversations)

            def _load(key):
                p = session_dir / f"{key}.npy"
                return np.load(p) if p.exists() else None

            codes_ch0 = _load("codes_ch0")
            T = codes_ch0.shape[0]

            # Load small arrays into memory at init; mimi features loaded per-sample
            conv_data = {
                "mimi_feat_ch0": np.load(str(session_dir / "mimi_feat_ch0.npy"), mmap_mode="r"),
                "mimi_feat_ch1": np.load(str(session_dir / "mimi_feat_ch1.npy"), mmap_mode="r"),
                "codes_ch0": codes_ch0,
                "codes_ch1": _load("codes_ch1"),
                "vad_ch0": _load("vad_ch0"),
                "vad_ch1": _load("vad_ch1"),
                "end_ch0": _load("end_ch0"),
                "end_ch1": _load("end_ch1"),
                "start_ch0": _load("start_ch0"),
                "start_ch1": _load("start_ch1"),
                "session_id": sid,
                "T": T,
            }
            self.conversations.append(conv_data)

            all_words.sort(key=lambda w: w.end)
            self.session_words[sid] = all_words
            word_ends = [w.end for w in all_words]

            start = 0
            while start + window_frames <= T:
                window_start_sec = start / MIMI_FRAME_RATE
                window_end_sec = (start + window_frames) / MIMI_FRAME_RATE

                lo = bisect.bisect_left(word_ends, window_start_sec)
                hi = bisect.bisect_right(word_ends, window_end_sec)
                num_words = hi - lo

                approx_tokens = int(num_words * 1.5) + self.num_sep_tokens + 1
                self.approx_text_lengths.append(approx_tokens)
                self.window_indices.append((conv_idx, start, lo, hi))

                start += self.hop_frames

        self.approx_text_lengths = np.array(self.approx_text_lengths)

        if missing_npz > 0:
            print(f"  [{split}] Warning: {missing_npz} SWB sessions missing npz/features")
        if missing_transcript > 0:
            print(f"  [{split}] Warning: {missing_transcript} SWB sessions missing transcripts")
        print(f"  [{split}] SWB: {len(self.conversations)} conversations, {len(self.window_indices)} windows")

    def __len__(self):
        return len(self.window_indices)

    def __getitem__(self, idx):
        conv_idx, start, word_lo, word_hi = self.window_indices[idx]
        conv = self.conversations[conv_idx]
        end = start + self.window_frames

        _zeros = lambda: np.zeros(self.window_frames, dtype=np.float32)
        _slice = lambda arr: arr[start:end].astype(np.float32) if arr is not None else _zeros()

        # Fast mmap slice — mmap pre-opened at init, no file descriptor overhead
        feat_ch0 = conv["mimi_feat_ch0"][start:end].astype(np.float32)
        feat_ch1 = conv["mimi_feat_ch1"][start:end].astype(np.float32)

        # Small arrays already in memory from init
        codes_ch0 = conv["codes_ch0"][start:end].astype(np.int64)
        codes_ch1 = conv["codes_ch1"][start:end].astype(np.int64)
        vad_ch0 = _slice(conv["vad_ch0"])
        vad_ch1 = _slice(conv["vad_ch1"])
        end_ch0 = _slice(conv["end_ch0"])
        end_ch1 = _slice(conv["end_ch1"])
        start_ch0 = _slice(conv["start_ch0"])
        start_ch1 = _slice(conv["start_ch1"])

        words = self.session_words[conv["session_id"]][word_lo:word_hi]

        do_swap = self.augment and torch.rand(1).item() < 0.5

        if do_swap:
            feat_ch0, feat_ch1 = feat_ch1, feat_ch0
            codes_ch0, codes_ch1 = codes_ch1, codes_ch0
            vad_ch0, vad_ch1 = vad_ch1, vad_ch0
            end_ch0, end_ch1 = end_ch1, end_ch0
            start_ch0, start_ch1 = start_ch1, start_ch0

        transcript = _format_transcript(words, do_swap=do_swap)
        full_text = SEPARATOR_TEXT + transcript
        encoded = self.tokenizer(full_text, add_special_tokens=False)
        token_ids = encoded["input_ids"]

        token_ids.append(self.eos_token_id)

        if len(token_ids) > self.max_text_tokens:
            token_ids = token_ids[:self.max_text_tokens - 1] + [self.eos_token_id]

        labels = list(token_ids)
        for i in range(min(self.num_sep_tokens, len(labels))):
            labels[i] = -100

        if self.soft_labels:
            end_ch0 = self._apply_soft_labels(end_ch0)
            end_ch1 = self._apply_soft_labels(end_ch1)
            start_ch0 = self._apply_soft_labels(start_ch0)
            start_ch1 = self._apply_soft_labels(start_ch1)

        seq_length = self.window_frames + len(token_ids)

        return {
            "mimi_feat_ch0": torch.from_numpy(feat_ch0),
            "mimi_feat_ch1": torch.from_numpy(feat_ch1),
            "codes_ch0": torch.from_numpy(codes_ch0),
            "codes_ch1": torch.from_numpy(codes_ch1),
            "vad_ch0": torch.from_numpy(vad_ch0),
            "vad_ch1": torch.from_numpy(vad_ch1),
            "end_ch0": torch.from_numpy(end_ch0),
            "end_ch1": torch.from_numpy(end_ch1),
            "start_ch0": torch.from_numpy(start_ch0),
            "start_ch1": torch.from_numpy(start_ch1),
            "text_input_ids": torch.tensor(token_ids, dtype=torch.long),
            "text_labels": torch.tensor(labels, dtype=torch.long),
            "seq_length": seq_length,
            "has_text": True,
        }

    def _apply_soft_labels(self, hard_labels):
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
        return np.clip(soft, 0.0, 1.0).astype(np.float32)


# ===================================================================
# Collator
# ===================================================================

class DualTaskCollator:
    """
    Collates batches for dual-task training.

    For SWB batches (has_text=True): pads text to batch-max length, creates attention masks.
    For Oto batches (has_text=False): simple stacking, no text fields.
    """

    def __call__(self, samples: list) -> dict:
        has_text = samples[0].get("has_text", False)

        batch = {
            "codes_ch0": torch.stack([s["codes_ch0"] for s in samples]),
            "codes_ch1": torch.stack([s["codes_ch1"] for s in samples]),
        }

        if "mimi_feat_ch0" in samples[0]:
            batch["mimi_feat_ch0"] = torch.stack([s["mimi_feat_ch0"] for s in samples])
            batch["mimi_feat_ch1"] = torch.stack([s["mimi_feat_ch1"] for s in samples])

        for key in ["vad_ch0", "vad_ch1", "end_ch0", "end_ch1", "start_ch0", "start_ch1"]:
            if key in samples[0]:
                batch[key] = torch.stack([s[key] for s in samples])

        if "has_shift" in samples[0]:
            batch["has_shift"] = torch.tensor([s["has_shift"] for s in samples])

        if has_text:
            text_ids_list = [s["text_input_ids"] for s in samples]
            text_labels_list = [s["text_labels"] for s in samples]
            max_len = max(t.size(0) for t in text_ids_list)

            padded_ids = torch.zeros(len(samples), max_len, dtype=torch.long)
            padded_labels = torch.full((len(samples), max_len), -100, dtype=torch.long)
            attention_mask = torch.zeros(len(samples), max_len, dtype=torch.long)

            for i, (ids, labels) in enumerate(zip(text_ids_list, text_labels_list)):
                L = ids.size(0)
                padded_ids[i, :L] = ids
                padded_labels[i, :L] = labels
                attention_mask[i, :L] = 1

            batch["text_input_ids"] = padded_ids
            batch["text_labels"] = padded_labels
            batch["text_attention_mask"] = attention_mask

        batch["has_text"] = has_text
        return batch


# ===================================================================
# Length-bucketed sampler
# ===================================================================

class LengthBucketedSampler(Sampler):
    """
    Groups samples by sequence length into mega-batches, sorts within each,
    then creates batch-size groups. Minimizes within-batch padding waste.

    Algorithm:
      1. Divide all indices into mega-batches of size batch_size * pool_factor
      2. Within each mega-batch, sort by sequence length
      3. Create consecutive groups of batch_size
      4. Shuffle the order of mega-batches (and groups within)
    """

    def __init__(
        self,
        lengths: np.ndarray,
        batch_size: int,
        pool_factor: int = 20,
        shuffle: bool = True,
        seed: int = 42,
    ):
        self.lengths = lengths
        self.batch_size = batch_size
        self.pool_factor = pool_factor
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = np.random.RandomState(self.seed + self.epoch)

        indices = np.arange(len(self.lengths))
        if self.shuffle:
            rng.shuffle(indices)

        pool_size = self.batch_size * self.pool_factor
        batches = []

        for pool_start in range(0, len(indices), pool_size):
            pool = indices[pool_start : pool_start + pool_size]
            pool_lengths = self.lengths[pool]
            sorted_order = np.argsort(pool_lengths)
            pool = pool[sorted_order]

            for batch_start in range(0, len(pool), self.batch_size):
                batch = pool[batch_start : batch_start + self.batch_size]
                if len(batch) == self.batch_size:
                    batches.append(batch)

        if self.shuffle:
            rng.shuffle(batches)

        for batch in batches:
            yield from batch.tolist()

    def __len__(self):
        return (len(self.lengths) // self.batch_size) * self.batch_size

    def set_epoch(self, epoch: int):
        self.epoch = epoch


# ===================================================================
# DataLoader creation helpers
# ===================================================================

def create_swb_dataloader(
    split: str = "train",
    batch_size: int = 12,
    num_workers: int = 4,
    use_length_bucketing: bool = True,
    **dataset_kwargs,
) -> Tuple[DataLoader, SWBDualTaskDataset]:
    ds = SWBDualTaskDataset(split=split, **dataset_kwargs)
    collator = DualTaskCollator()

    if use_length_bucketing and split == "train" and len(ds) > 0:
        total_lengths = WINDOW_FRAMES + ds.approx_text_lengths
        sampler = LengthBucketedSampler(total_lengths, batch_size=batch_size)
        loader = DataLoader(
            ds, batch_size=batch_size, sampler=sampler,
            num_workers=num_workers, pin_memory=True,
            collate_fn=collator, drop_last=True,
        )
    else:
        loader = DataLoader(
            ds, batch_size=batch_size, shuffle=(split == "train"),
            num_workers=num_workers, pin_memory=True,
            collate_fn=collator, drop_last=(split == "train"),
        )

    return loader, ds


def create_oto_dataloader(
    split: str = "train",
    batch_size: int = 12,
    num_workers: int = 4,
    **dataset_kwargs,
) -> DataLoader:
    """Creates an otoSpeech DataLoader using the existing OtoSpeechDataset."""
    from dualturn.data.dataset import OtoSpeechDataset

    default_kwargs = dict(
        window_frames=WINDOW_FRAMES,
        use_mimi_features=True,
        soft_labels=True,
        label_mode="start_end",
    )
    default_kwargs.update(dataset_kwargs)

    ds = OtoSpeechDataset(split=split, **default_kwargs)
    collator = DualTaskCollator()

    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=(split == "train"),
        num_workers=num_workers, pin_memory=True,
        collate_fn=collator, drop_last=(split == "train"),
    )
    return loader
