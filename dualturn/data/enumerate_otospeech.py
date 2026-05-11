"""
Phase 1a: Enumerate all otoSpeech 280h sessions and collect metadata.

Streams through the HF dataset (already cached), extracts metadata from
each session's JSON without decoding audio, and saves to metadata JSON.

Output: data/otospeech_metadata.json

Usage:
    python -m dualturn.data.enumerate_otospeech
"""

import json
import time
from pathlib import Path
from collections import Counter

from datasets import load_dataset
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = REPO_ROOT / "data" / "otospeech_metadata.json"

DATASET_NAME = "otoearth/otoSpeech-full-duplex-280h"


def main():
    print("=" * 70)
    print("Phase 1a: Enumerate otoSpeech 280h sessions")
    print("=" * 70)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(DATASET_NAME, split="train", streaming=True)

    sessions = []
    total_duration = 0.0
    speaker_ids = set()
    session_types = Counter()
    durations = []

    t0 = time.time()
    for sample in tqdm(ds, desc="Enumerating sessions"):
        meta = sample["json"]
        sid = sample["__key__"]
        dur = meta["duration"]

        speakers = []
        for sp in meta.get("speakers", []):
            speakers.append({
                "channel": sp["channel"],
                "gender": sp["gender"],
                "speaker_id": sp["speaker_id"],
                "first_language": sp.get("first_language", ""),
                "residence_country": sp.get("residence_country", ""),
            })
            speaker_ids.add(sp["speaker_id"])

        redacted = []
        for seg in meta.get("redacted_segments", []):
            redacted.append({
                "start_sec": seg["start_sec"],
                "end_sec": seg["end_sec"],
            })

        scores = []
        for sc in meta.get("scores", []):
            scores.append({
                "speaker_id": sc["speaker_id"],
                "audio_rank": sc.get("audio_rank", "unknown"),
            })

        sessions.append({
            "session_id": sid,
            "duration_s": dur,
            "session_type": meta.get("session_type", "unknown"),
            "language": meta.get("language", "unknown"),
            "speakers": speakers,
            "redacted_segments": redacted,
            "scores": scores,
        })

        total_duration += dur
        session_types[meta.get("session_type", "unknown")] += 1
        durations.append(dur)

    elapsed = time.time() - t0

    # Save metadata
    output = {
        "dataset": DATASET_NAME,
        "total_sessions": len(sessions),
        "total_hours": total_duration / 3600,
        "unique_speakers": len(speaker_ids),
        "sessions": sessions,
    }
    with open(OUTPUT_PATH, "w") as f:
        json.dump(output, f, indent=2)

    # Print summary
    print(f"\n{'=' * 70}")
    print(f"SUMMARY")
    print(f"{'=' * 70}")
    print(f"  Total sessions:   {len(sessions)}")
    print(f"  Total duration:   {total_duration / 3600:.1f} hours ({total_duration:.0f}s)")
    print(f"  Unique speakers:  {len(speaker_ids)}")
    print(f"  Enumeration time: {elapsed:.1f}s")
    print(f"\n  Session types:")
    for stype, count in session_types.most_common():
        print(f"    {stype:25s}: {count}")

    import numpy as np
    durs = np.array(durations)
    print(f"\n  Duration stats:")
    print(f"    min:    {durs.min():.0f}s ({durs.min()/60:.1f} min)")
    print(f"    max:    {durs.max():.0f}s ({durs.max()/60:.1f} min)")
    print(f"    mean:   {durs.mean():.0f}s ({durs.mean()/60:.1f} min)")
    print(f"    median: {np.median(durs):.0f}s ({np.median(durs)/60:.1f} min)")

    redacted_counts = [len(s["redacted_segments"]) for s in sessions]
    redacted_sessions = sum(1 for c in redacted_counts if c > 0)
    print(f"\n  Redacted segments:")
    print(f"    Sessions with redactions: {redacted_sessions}/{len(sessions)}")
    print(f"    Total redacted segments:  {sum(redacted_counts)}")

    # Sample entries
    print(f"\n  Sample entries (first 5):")
    for s in sessions[:5]:
        spk = [(sp["channel"], sp["gender"], sp["speaker_id"][:8]) for sp in s["speakers"]]
        print(f"    {s['session_id'][:16]}.. type={s['session_type']:15s} "
              f"dur={s['duration_s']:.0f}s speakers={spk} "
              f"redacted={len(s['redacted_segments'])}")

    print(f"\n  Saved to: {OUTPUT_PATH}")
    print(f"  File size: {OUTPUT_PATH.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
