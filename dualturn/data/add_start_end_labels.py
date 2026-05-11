#!/usr/bin/env python3
"""Add start/end (speech onset / offset) labels to processed sessions.

Derives binary onset/offset labels from the cleaned VAD per channel:
  start[t] = 1 at frames where speech begins (0->1 transition, including frame 0)
  end[t]   = 1 at frames where speech ends   (1->0 transition or final voiced frame)

Operates on the canonical per-session .npy directory layout. Writes:
  <session_dir>/{start_ch0, start_ch1, end_ch0, end_ch1}.npy

Usage:
  python -m dualturn.data.add_start_end_labels data/otospeech_processed_npy
  python -m dualturn.data.add_start_end_labels data/switchboard_processed_npy --dry-run
"""

import argparse
import sys
from pathlib import Path

import numpy as np


def vad_to_start_end(vad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Derive start (onset) and end (offset) labels from binary VAD.

    Both edges are handled symmetrically:
      - first-frame speech marks start[0]=1
      - last-frame speech marks end[-1]=1
    """
    start = np.zeros_like(vad)
    end = np.zeros_like(vad)
    if len(vad) == 0:
        return start, end

    # Internal transitions
    for t in range(len(vad) - 1):
        if vad[t] == 1 and vad[t + 1] == 0:
            end[t] = 1
        if vad[t] == 0 and vad[t + 1] == 1:
            start[t + 1] = 1

    # Edge cases: speech active at frame 0 or final frame
    if vad[0] == 1:
        start[0] = 1
    if vad[-1] == 1:
        end[-1] = 1

    return start, end


def process_session_dir(session_dir: Path, dry_run: bool = False) -> dict:
    """Add start/end labels to a single per-session .npy directory.

    Reads vad_ch0.npy / vad_ch1.npy, writes start_{ch0,ch1}.npy + end_{ch0,ch1}.npy.
    """
    vad0 = session_dir / "vad_ch0.npy"
    vad1 = session_dir / "vad_ch1.npy"
    if not vad0.exists() or not vad1.exists():
        return {"status": "skipped", "reason": "no VAD data"}

    if not dry_run and all((session_dir / f"{k}.npy").exists()
                           for k in ("start_ch0", "start_ch1", "end_ch0", "end_ch1")):
        return {"status": "skipped", "reason": "already has start/end"}

    vad_ch0 = np.load(vad0)
    vad_ch1 = np.load(vad1)
    start_ch0, end_ch0 = vad_to_start_end(vad_ch0)
    start_ch1, end_ch1 = vad_to_start_end(vad_ch1)

    stats = {
        "status": "dry_run" if dry_run else "ok",
        "T": int(len(vad_ch0)),
        "start_ch0": int(start_ch0.sum()),
        "end_ch0":   int(end_ch0.sum()),
        "start_ch1": int(start_ch1.sum()),
        "end_ch1":   int(end_ch1.sum()),
    }
    if not dry_run:
        np.save(session_dir / "start_ch0.npy", start_ch0.astype(np.int8))
        np.save(session_dir / "end_ch0.npy",   end_ch0.astype(np.int8))
        np.save(session_dir / "start_ch1.npy", start_ch1.astype(np.int8))
        np.save(session_dir / "end_ch1.npy",   end_ch1.astype(np.int8))
    return stats


def main():
    parser = argparse.ArgumentParser(description="Add start/end labels to processed sessions")
    parser.add_argument("data_dir", type=str,
                        help="Directory containing per-session subdirectories with vad_ch{0,1}.npy")
    parser.add_argument("--dry-run", action="store_true", help="Compute stats without saving")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        print(f"Error: {data_dir} is not a directory")
        sys.exit(1)

    session_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    print(f"Found {len(session_dirs)} session directories in {data_dir}")

    if args.dry_run:
        print("DRY RUN -- will not modify files\n")

    ok, skipped, errors = 0, 0, 0
    total_starts, total_ends = 0, 0

    for i, d in enumerate(session_dirs):
        try:
            stats = process_session_dir(d, dry_run=args.dry_run)
            if stats["status"] in ("ok", "dry_run"):
                ok += 1
                total_starts += stats["start_ch0"] + stats["start_ch1"]
                total_ends   += stats["end_ch0"]   + stats["end_ch1"]
            else:
                skipped += 1
        except Exception as e:
            errors += 1
            print(f"  ERROR {d.name}: {e}")

        if (i + 1) % 200 == 0 or (i + 1) == len(session_dirs):
            print(f"  [{i+1}/{len(session_dirs)}] ok={ok} skipped={skipped} errors={errors}")

    print(f"\nDone. ok={ok}, skipped={skipped}, errors={errors}")
    print(f"Total start events: {total_starts}, total end events: {total_ends}")
    if ok > 0:
        print(f"Avg per session: {total_starts/ok:.1f} starts, {total_ends/ok:.1f} ends")


if __name__ == "__main__":
    main()
