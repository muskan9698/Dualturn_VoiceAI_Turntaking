"""
Phase 1d: Create train/val/test splits for otoSpeech and Switchboard.

otoSpeech: 80/10/10 session-level random split (seed=42). Speaker-disjoint is
infeasible (99.6% in one connected component), so we split by conversation.

Switchboard: Standard split matching TurnGPT (Ekstedt & Skantze 2020):
session IDs sorted lexicographically, first 2000=train, next 300=val,
last 138=test (3 sessions without audio are dropped, total 2438).

Outputs:
    data/splits.json                   (otoSpeech)
    data/switchboard_splits.json       (Switchboard)

Usage:
    python -m dualturn.data.create_splits                   # both datasets
    python -m dualturn.data.create_splits --dataset oto     # otoSpeech only
    python -m dualturn.data.create_splits --dataset swb     # Switchboard only
"""

import argparse
import json
import random
import numpy as np
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
METADATA_PATH = REPO_ROOT / "data" / "otospeech_metadata.json"
PROCESSED_DIR = REPO_ROOT / "data" / "otospeech_processed_npy"
OUTPUT_PATH = REPO_ROOT / "data" / "splits.json"

SWB_PROCESSED_DIR = REPO_ROOT / "data" / "switchboard_processed_npy"
SWB_OUTPUT_PATH = REPO_ROOT / "data" / "switchboard_splits.json"

# Sessions that the Switchboard-1 release ships without usable audio. These are
# excluded from every split. Encoded here so the split is reproducible without
# needing the audio on hand.
SWB_SESSIONS_WITHOUT_AUDIO = ["sw02289", "sw04361", "sw04379"]

# TurnGPT (Ekstedt & Skantze, 2020) convention.
SWB_TRAIN_N = 2000
SWB_VAL_N = 300
SWB_TEST_N = 138

SEED = 42
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10


def create_otospeech_splits():
    print("=" * 70)
    print("otoSpeech train/val/test splits")
    print("=" * 70)

    # Load metadata
    with open(METADATA_PATH) as f:
        metadata = json.load(f)

    sessions = metadata["sessions"]
    print(f"\nTotal sessions in metadata: {len(sessions)}")

    # Check which sessions have been processed (dir per session in npy layout)
    processed_ids = {p.name for p in PROCESSED_DIR.iterdir() if p.is_dir()} if PROCESSED_DIR.exists() else set()
    print(f"Processed session dirs found: {len(processed_ids)}")

    # Use all sessions from metadata for split assignment (so splits.json
    # is stable regardless of how many have been processed so far)
    session_ids = [s["session_id"] for s in sessions]

    # Shuffle with fixed seed
    rng = random.Random(SEED)
    shuffled = session_ids.copy()
    rng.shuffle(shuffled)

    # Split
    n = len(shuffled)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    train_ids = set(shuffled[:n_train])
    val_ids = set(shuffled[n_train:n_train + n_val])
    test_ids = set(shuffled[n_train + n_val:])

    print(f"\nSplit allocation:")
    print(f"  Train: {len(train_ids)} sessions")
    print(f"  Val:   {len(val_ids)} sessions")
    print(f"  Test:  {len(test_ids)} sessions")

    # Build split mapping
    split_map = {}
    for sid in train_ids:
        split_map[sid] = "train"
    for sid in val_ids:
        split_map[sid] = "val"
    for sid in test_ids:
        split_map[sid] = "test"

    # Compute per-split statistics using metadata
    session_lookup = {s["session_id"]: s for s in sessions}

    for split_name, split_ids in [("train", train_ids), ("val", val_ids), ("test", test_ids)]:
        durations = [session_lookup[sid]["duration_s"] for sid in split_ids]
        total_hrs = sum(durations) / 3600
        speakers_in_split = set()
        for sid in split_ids:
            for sp in session_lookup[sid]["speakers"]:
                speakers_in_split.add(sp["speaker_id"])
        n_redacted = sum(
            1 for sid in split_ids if len(session_lookup[sid]["redacted_segments"]) > 0
        )
        types = [session_lookup[sid]["session_type"] for sid in split_ids]
        type_counts = {t: types.count(t) for t in set(types)}

        available = len(split_ids & processed_ids) if processed_ids else "?"

        print(f"\n  {split_name.upper()}:")
        print(f"    Sessions:   {len(split_ids)} (processed: {available})")
        print(f"    Duration:   {total_hrs:.1f} hours")
        print(f"    Speakers:   {len(speakers_in_split)} unique")
        print(f"    Redacted:   {n_redacted} sessions with redactions")
        print(f"    Types:      {type_counts}")

    # Check speaker overlap between splits
    def get_speakers(ids):
        spks = set()
        for sid in ids:
            for sp in session_lookup[sid]["speakers"]:
                spks.add(sp["speaker_id"])
        return spks

    train_spk = get_speakers(train_ids)
    val_spk = get_speakers(val_ids)
    test_spk = get_speakers(test_ids)

    tv_overlap = train_spk & val_spk
    tt_overlap = train_spk & test_spk
    vt_overlap = val_spk & test_spk

    print(f"\n  Speaker overlap (expected, not avoidable):")
    print(f"    Train-Val:  {len(tv_overlap)} speakers")
    print(f"    Train-Test: {len(tt_overlap)} speakers")
    print(f"    Val-Test:   {len(vt_overlap)} speakers")

    # Save
    output = {
        "seed": SEED,
        "ratios": {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": TEST_RATIO},
        "total_sessions": len(sessions),
        "splits": split_map,
        "split_counts": {
            "train": len(train_ids),
            "val": len(val_ids),
            "test": len(test_ids),
        },
    }

    with open(OUTPUT_PATH, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n  Saved to: {OUTPUT_PATH}")
    print(f"  File size: {OUTPUT_PATH.stat().st_size / 1024:.1f} KB")


def create_switchboard_splits():
    """Standard Switchboard split: lex-sorted session IDs from the full 2438-conversation
    release, first 2000=train, next 300=val, last 138=test. The 3 sessions without audio
    (sw02289, sw04361, sw04379) are kept in the split mapping so that the lex-sort indices
    are stable regardless of which sessions you processed locally; consumers should filter
    them out using the `sessions_without_audio` list."""
    print("=" * 70)
    print("Switchboard train/val/test splits (TurnGPT convention)")
    print("=" * 70)

    if not SWB_PROCESSED_DIR.exists():
        print(f"\n  ERROR: {SWB_PROCESSED_DIR} not found. Run process_switchboard first.")
        return

    discovered = {p.name for p in SWB_PROCESSED_DIR.iterdir() if p.is_dir()}
    # Always include the 3 known audio-missing sessions so the lex-sort indices match
    # the TurnGPT canonical split, regardless of which processed dirs are present.
    all_sids = sorted(discovered | set(SWB_SESSIONS_WITHOUT_AUDIO))
    print(f"\n  Discovered session dirs: {len(discovered)}")
    print(f"  Including {len(SWB_SESSIONS_WITHOUT_AUDIO)} audio-missing IDs in split map: total {len(all_sids)}")

    expected = SWB_TRAIN_N + SWB_VAL_N + SWB_TEST_N
    if len(all_sids) != expected:
        print(f"  WARNING: expected {expected} sessions, got {len(all_sids)}. "
              f"Continuing — first {SWB_TRAIN_N} -> train, next {SWB_VAL_N} -> val, rest -> test.")

    split_map = {}
    for sid in all_sids[:SWB_TRAIN_N]:
        split_map[sid] = "train"
    for sid in all_sids[SWB_TRAIN_N:SWB_TRAIN_N + SWB_VAL_N]:
        split_map[sid] = "val"
    for sid in all_sids[SWB_TRAIN_N + SWB_VAL_N:]:
        split_map[sid] = "test"

    counts = {"train": 0, "val": 0, "test": 0}
    for sp in split_map.values():
        counts[sp] += 1
    print(f"\n  Split counts (including audio-missing): {counts}")

    output = {
        "description": (
            "Standard Switchboard split matching TurnGPT (Ekstedt & Skantze 2020). "
            "Sessions sorted by ID, first 2000=train, next 300=val, last 138=test."
        ),
        "total_sessions": len(all_sids),
        "split_counts": counts,
        "sessions_without_audio": SWB_SESSIONS_WITHOUT_AUDIO,
        "splits": split_map,
    }
    with open(SWB_OUTPUT_PATH, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Saved to: {SWB_OUTPUT_PATH}")
    print(f"  File size: {SWB_OUTPUT_PATH.stat().st_size / 1024:.1f} KB")


def main():
    ap = argparse.ArgumentParser(description="Create train/val/test splits for otoSpeech and/or Switchboard")
    ap.add_argument("--dataset", choices=["oto", "swb", "both"], default="both",
                    help="Which dataset(s) to split (default: both)")
    args = ap.parse_args()

    if args.dataset in ("oto", "both"):
        create_otospeech_splits()
        print()
    if args.dataset in ("swb", "both"):
        create_switchboard_splits()


if __name__ == "__main__":
    main()
