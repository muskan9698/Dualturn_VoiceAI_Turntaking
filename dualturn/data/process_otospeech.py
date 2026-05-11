"""
Phase 1b: Process otoSpeech conversations -> Mimi codebooks + VAD shift labels.

Single-pass per conversation:
  1. Load stereo FLAC (48kHz) from HF dataset
  2. Resample -> 24kHz (Mimi) and 16kHz (Silero VAD)
  3. Mimi-encode each channel -> codebook indices [T, 8] at 12.5Hz
  4. Silero VAD per channel -> clean -> tag shifts -> 12.5Hz frame labels
  5. Save compressed .npz

Output: data/otospeech_processed_npy/{session_id}/{codes_ch0,codes_ch1,vad_ch0,vad_ch1,
        vad_ch0_50hz,vad_ch1_50hz,shift_ch0,shift_ch1}.npy + metadata.json

Usage:
  python -m dualturn.data.process_otospeech                  # process all
  python -m dualturn.data.process_otospeech --limit 3        # process first 3 only (for testing)
  python -m dualturn.data.process_otospeech --skip-existing   # resume interrupted run
"""

import argparse
import gc
import json
import time
import numpy as np
import torch
import torchaudio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tqdm import tqdm

# -- Config --
DATASET_NAME = "otoearth/otoSpeech-full-duplex-280h"
ORIG_SR = 48000
MIMI_SR = 24000
VAD_SR = 16000
MIMI_FRAME_RATE = 12.5  # Hz
VAD_FRAME_RATE = 50      # Hz (20ms frames)
VAD_FRAME_MS = 1000 / VAD_FRAME_RATE  # 20ms

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO_ROOT / "data" / "otospeech_processed_npy"


# ===================================================================
# VAD utilities
# ===================================================================

def clean_vad(vad, min_speech_ms=150, min_silence_ms=150):
    """Remove short speech bursts and fill short silence gaps."""
    vad = vad.copy()
    n = len(vad)
    min_speech = int(min_speech_ms / VAD_FRAME_MS)
    min_silence = int(min_silence_ms / VAD_FRAME_MS)

    # Remove short speech bursts
    in_speech = False
    start = 0
    for i in range(n):
        if vad[i] == 1 and not in_speech:
            start = i
            in_speech = True
        elif vad[i] == 0 and in_speech:
            if (i - start) < min_speech:
                vad[start:i] = 0
            in_speech = False

    # Fill short silence gaps
    in_silence = False
    start = 0
    for i in range(n):
        if vad[i] == 0 and not in_silence:
            start = i
            in_silence = True
        elif vad[i] == 1 and in_silence:
            if (i - start) < min_silence:
                vad[start:i] = 1
            in_silence = False

    return vad


def get_speech_segments(vad):
    """Extract contiguous speech segments as (start, end) frame pairs."""
    segments = []
    in_speech = False
    start = 0
    for i in range(len(vad)):
        if vad[i] == 1 and not in_speech:
            start = i
            in_speech = True
        elif vad[i] == 0 and in_speech:
            segments.append((start, i))
            in_speech = False
    if in_speech:
        segments.append((start, len(vad)))
    return segments


def tag_shifts(vad_self, vad_other):
    """
    Tag shifts for one channel.
    Shift = other speaker spoke during gap between self's speech segments.
    Returns list of dicts with gap_start_s, gap_end_s, is_shift.
    """
    segments = get_speech_segments(vad_self)
    results = []

    for i in range(1, len(segments)):
        gap_start = segments[i - 1][1]
        gap_end = segments[i][0]
        gap_frames = gap_end - gap_start

        if gap_frames <= 0:
            continue

        other_in_gap = vad_other[gap_start:gap_end]
        other_active = bool(other_in_gap.any())

        results.append({
            "gap_start_s": gap_start * VAD_FRAME_MS / 1000,
            "gap_end_s": gap_end * VAD_FRAME_MS / 1000,
            "is_shift": other_active,
            "gap_ms": gap_frames * VAD_FRAME_MS,
        })

    return results


def shifts_to_mimi_frames(shifts, n_mimi_frames):
    """
    Convert shift events to binary labels at Mimi frame rate (12.5Hz).
    Label is placed at gap_start (when speaker stops) = anticipatory signal.
    """
    labels = np.zeros(n_mimi_frames, dtype=np.int8)
    for s in shifts:
        if not s["is_shift"]:
            continue
        frame_idx = int(s["gap_start_s"] * MIMI_FRAME_RATE)
        if 0 <= frame_idx < n_mimi_frames:
            labels[frame_idx] = 1
    return labels


def vad_to_mimi_frames(vad_50hz, n_mimi_frames):
    """
    Downsample VAD from 50Hz to 12.5Hz (4:1 ratio).
    A Mimi frame is "speech" if majority of its 4 VAD frames are speech.
    """
    ratio = int(VAD_FRAME_RATE / MIMI_FRAME_RATE)  # 4
    labels = np.zeros(n_mimi_frames, dtype=np.int8)
    for i in range(n_mimi_frames):
        start = i * ratio
        end = min(start + ratio, len(vad_50hz))
        if start < len(vad_50hz):
            labels[i] = 1 if vad_50hz[start:end].mean() >= 0.5 else 0
    return labels


# ===================================================================
# Silero VAD wrapper
# ===================================================================

def silero_vad_per_frame(waveform_16k, vad_model, sr=16000, frame_ms=20):
    """
    Run Silero VAD on 16kHz mono waveform.
    Returns per-frame binary labels at 50Hz (20ms frames).
    """
    from silero_vad import get_speech_timestamps

    wav_tensor = torch.from_numpy(waveform_16k).float()
    timestamps = get_speech_timestamps(
        wav_tensor, vad_model, sampling_rate=sr,
        threshold=0.5, min_speech_duration_ms=100,
        min_silence_duration_ms=50,
    )

    frame_samples = int(frame_ms / 1000 * sr)  # 320
    n_frames = len(waveform_16k) // frame_samples
    vad = np.zeros(n_frames, dtype=np.int8)

    for ts in timestamps:
        start_frame = ts["start"] // frame_samples
        end_frame = min(ts["end"] // frame_samples, n_frames)
        vad[start_frame:end_frame] = 1

    return vad


# ===================================================================
# Main processing
# ===================================================================

def process_one_conversation(sample, mimi, vad_models, resampler_24k, resampler_16k):
    """
    Process a single conversation: Mimi encode + VAD + shift labels.

    Optimized: VAD runs on 2 CPU threads in parallel, overlapped with
    Mimi encoding on GPU. Total speedup ~2x vs sequential.
    """
    session_id = sample["__key__"]
    meta = sample["json"]
    duration_s = meta["duration"]

    # 1. Decode stereo FLAC
    audio_samples = sample["flac"].get_all_samples()
    audio_48k = audio_samples.data  # [2, T] at 48kHz

    # 2. Resample
    audio_24k = resampler_24k(audio_48k)  # [2, T_24k]
    audio_16k = resampler_16k(audio_48k)  # [2, T_16k]
    del audio_48k

    # 3. Run Mimi (GPU) and VAD (CPU) in parallel
    # VAD: 2 channels on separate CPU threads (Silero releases GIL)
    # Mimi: sequential on GPU (overlaps with VAD CPU work)
    vad_futures = []
    with ThreadPoolExecutor(max_workers=2) as vad_pool:
        # Launch VAD on both channels immediately
        for ch in range(2):
            wav_np = audio_16k[ch].numpy()
            vad_futures.append(
                vad_pool.submit(silero_vad_per_frame, wav_np, vad_models[ch])
            )

        # While VAD runs on CPU, do Mimi encoding on GPU
        codes_list = []
        for ch in range(2):
            ch_audio = audio_24k[ch:ch+1].unsqueeze(0).cuda()  # [1, 1, T_24k]
            with torch.no_grad():
                codes = mimi.encode(ch_audio)  # [1, 8, T_mimi]
            codes = codes[0].T.cpu().numpy().astype(np.int16)  # [T_mimi, 8]
            codes_list.append(codes)
            del ch_audio
            torch.cuda.empty_cache()

        # Collect VAD results (blocks until threads finish)
        vad_ch0_raw = vad_futures[0].result()
        vad_ch1_raw = vad_futures[1].result()

    del audio_24k, audio_16k
    n_mimi_frames = min(codes_list[0].shape[0], codes_list[1].shape[0])
    codes_ch0 = codes_list[0][:n_mimi_frames]
    codes_ch1 = codes_list[1][:n_mimi_frames]

    # 4. Clean VAD
    vad_ch0_clean = clean_vad(vad_ch0_raw)
    vad_ch1_clean = clean_vad(vad_ch1_raw)

    # 5. Tag shifts
    shifts_ch0 = tag_shifts(vad_ch0_clean, vad_ch1_clean)
    shifts_ch1 = tag_shifts(vad_ch1_clean, vad_ch0_clean)

    # 6. Convert to Mimi frame labels
    shift_ch0 = shifts_to_mimi_frames(
        [s for s in shifts_ch0 if s["is_shift"]], n_mimi_frames
    )
    shift_ch1 = shifts_to_mimi_frames(
        [s for s in shifts_ch1 if s["is_shift"]], n_mimi_frames
    )

    # Also save cleaned VAD at Mimi frame rate (useful for masking/debugging)
    vad_ch0_mimi = vad_to_mimi_frames(vad_ch0_clean, n_mimi_frames)
    vad_ch1_mimi = vad_to_mimi_frames(vad_ch1_clean, n_mimi_frames)

    # Stats for logging
    n_shifts_ch0 = int(shift_ch0.sum())
    n_shifts_ch1 = int(shift_ch1.sum())
    speech_pct_ch0 = vad_ch0_mimi.mean() * 100
    speech_pct_ch1 = vad_ch1_mimi.mean() * 100

    return {
        "codes_ch0": codes_ch0,
        "codes_ch1": codes_ch1,
        "shift_ch0": shift_ch0,
        "shift_ch1": shift_ch1,
        "vad_ch0": vad_ch0_mimi,
        "vad_ch1": vad_ch1_mimi,
        "vad_ch0_50hz": vad_ch0_raw,     # raw Silero VAD at 50Hz (before cleaning)
        "vad_ch1_50hz": vad_ch1_raw,     # for post-MVP label regeneration
        "duration_s": duration_s,
        "session_id": session_id,
        "n_shifts_ch0": n_shifts_ch0,
        "n_shifts_ch1": n_shifts_ch1,
        "speech_pct_ch0": speech_pct_ch0,
        "speech_pct_ch1": speech_pct_ch1,
    }


def main():
    parser = argparse.ArgumentParser(description="Process otoSpeech -> Mimi codes + shift labels")
    parser.add_argument("--limit", type=int, default=None, help="Process only first N conversations")
    parser.add_argument("--skip-existing", action="store_true", help="Skip already processed sessions")
    args = parser.parse_args()

    print("=" * 70)
    print("Phase 1b: Process otoSpeech -> Mimi codebooks + shift labels")
    print("=" * 70)

    # Load models
    print("\nLoading Mimi codec...")
    from moshi.models.loaders import get_mimi, MIMI_NAME, DEFAULT_REPO
    from huggingface_hub import hf_hub_download
    mimi_path = hf_hub_download(DEFAULT_REPO, MIMI_NAME)
    mimi = get_mimi(mimi_path, device="cuda")
    mimi.eval()

    print("Loading Silero VAD (2 instances for parallel processing)...")
    from silero_vad import load_silero_vad
    vad_models = [load_silero_vad(), load_silero_vad()]

    # Resamplers
    resampler_24k = torchaudio.transforms.Resample(orig_freq=ORIG_SR, new_freq=MIMI_SR)
    resampler_16k = torchaudio.transforms.Resample(orig_freq=ORIG_SR, new_freq=VAD_SR)

    # Load dataset (streaming from HF cache)
    print("Loading otoSpeech dataset (streaming)...")
    from datasets import load_dataset
    ds = load_dataset(DATASET_NAME, split="train", streaming=True)

    # Track stats
    processed = 0
    skipped = 0
    failed = 0
    total_shifts = 0
    total_duration = 0.0
    t0 = time.time()

    total = args.limit or 1125
    pbar = tqdm(total=total, desc="Processing")

    for sample in ds:
        if args.limit and processed + skipped >= args.limit:
            break

        session_id = sample["__key__"]
        session_dir = OUTPUT_DIR / session_id

        if args.skip_existing and (session_dir / "metadata.json").exists():
            skipped += 1
            pbar.update(1)
            continue

        try:
            result = process_one_conversation(
                sample, mimi, vad_models, resampler_24k, resampler_16k
            )

            # Save as npy directory
            session_dir.mkdir(parents=True, exist_ok=True)
            for key in ["codes_ch0", "codes_ch1", "shift_ch0", "shift_ch1",
                        "vad_ch0", "vad_ch1", "vad_ch0_50hz", "vad_ch1_50hz"]:
                np.save(session_dir / f"{key}.npy", result[key])
            with open(session_dir / "metadata.json", "w") as f:
                json.dump({
                    "session_id": result["session_id"],
                    "duration_s": float(result["duration_s"]),
                }, f)

            n_s0 = result["n_shifts_ch0"]
            n_s1 = result["n_shifts_ch1"]
            dur = result["duration_s"]
            sp0 = result["speech_pct_ch0"]
            sp1 = result["speech_pct_ch1"]
            fsize = sum(f.stat().st_size for f in session_dir.glob("*.npy")) / 1024

            total_shifts += n_s0 + n_s1
            total_duration += dur
            processed += 1

            pbar.set_postfix(
                sid=session_id[:12],
                shifts=f"{n_s0}+{n_s1}",
                speech=f"{sp0:.0f}/{sp1:.0f}%",
                kb=f"{fsize:.0f}",
            )
            tqdm.write(
                f"  [{processed:4d}] {session_id[:16]}.. "
                f"dur={dur:.0f}s frames={result['codes_ch0'].shape[0]} "
                f"shifts={n_s0}+{n_s1} speech={sp0:.0f}/{sp1:.0f}% "
                f"codes=[{result['codes_ch0'].min()},{result['codes_ch0'].max()}] "
                f"dir={fsize:.0f}KB"
            )

        except Exception as e:
            failed += 1
            tqdm.write(f"  FAILED {session_id[:16]}.. : {e}")

        pbar.update(1)
        gc.collect()

    pbar.close()
    elapsed = time.time() - t0

    # Summary
    print(f"\n{'=' * 70}")
    print(f"PROCESSING COMPLETE")
    print(f"{'=' * 70}")
    print(f"  Processed:  {processed}")
    print(f"  Skipped:    {skipped}")
    print(f"  Failed:     {failed}")
    print(f"  Total time: {elapsed:.0f}s ({elapsed/60:.1f} min)")
    if processed > 0:
        print(f"  Avg time per conversation: {elapsed/processed:.1f}s")
        print(f"  Total duration processed: {total_duration/3600:.1f}h")
        print(f"  Total shifts: {total_shifts}")
        shifts_per_min = total_shifts / (total_duration / 60) if total_duration > 0 else 0
        print(f"  Avg shifts/min (both channels): {shifts_per_min:.1f}")
    print(f"\n  Output directory: {OUTPUT_DIR}")
    total_size = sum(f.stat().st_size for f in OUTPUT_DIR.rglob("*.npy")) / 1e6
    print(f"  Total .npy size: {total_size:.1f} MB")


if __name__ == "__main__":
    main()
