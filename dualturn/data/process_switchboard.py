"""
Phase 1b-SW: Process Switchboard conversations -> Mimi codebooks + VAD shift labels.

Same pipeline as process_otospeech.py, adapted for Switchboard file layout:
  - Audio: separate mono WAV files per channel (16kHz)
    {REPO_ROOT}/data/switchboard/audio_wav/swXXXXXA.wav  (channel 0)
    {REPO_ROOT}/data/switchboard/audio_wav/swXXXXXB.wav  (channel 1)
  - Conversation ID: numeric part, e.g. "sw02001"

Single-pass per conversation:
  1. Load mono WAVs for both channels (16kHz)
  2. Resample -> 24kHz (Mimi); 16kHz is used directly for VAD
  3. Mimi-encode each channel -> codebook indices [T, 8] at 12.5Hz
  4. Silero VAD per channel -> clean -> tag shifts -> 12.5Hz frame labels
  5. Save as per-session .npy directory

Output: data/switchboard_processed_npy/{conv_id}/{codes_ch0,codes_ch1,vad_ch0,vad_ch1,
        vad_ch0_50hz,vad_ch1_50hz,shift_ch0,shift_ch1}.npy + metadata.json

Usage:
  python -m dualturn.data.process_switchboard                   # process all
  python -m dualturn.data.process_switchboard --limit 3         # process first 3 only (for testing)
  python -m dualturn.data.process_switchboard --skip-existing   # resume interrupted run
"""

import argparse
import gc
import json
import time
import numpy as np
import torch
import torchaudio
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tqdm import tqdm

# -- Config --
REPO_ROOT = Path(__file__).resolve().parents[2]
SWITCHBOARD_DIR = REPO_ROOT / "data" / "switchboard"
AUDIO_DIR = SWITCHBOARD_DIR / "audio_wav"
ORIG_SR = 16000   # Switchboard audio is 16kHz
MIMI_SR = 24000
VAD_SR = 16000
MIMI_FRAME_RATE = 12.5  # Hz
VAD_FRAME_RATE = 50      # Hz (20ms frames)
VAD_FRAME_MS = 1000 / VAD_FRAME_RATE  # 20ms

OUTPUT_DIR = REPO_ROOT / "data" / "switchboard_processed_npy"


# ===================================================================
# VAD utilities (same as process_otospeech.py)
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
# Discover conversations
# ===================================================================

def discover_conversations():
    """
    Scan audio directory and pair A/B channels into conversations.
    Returns list of (conv_id, path_A, path_B) sorted by conv_id.
    """
    files = defaultdict(dict)
    for wav_path in AUDIO_DIR.glob("sw*.wav"):
        name = wav_path.stem           # e.g. "sw02001A"
        conv_num = name[2:-1]          # e.g. "02001"
        channel = name[-1]            # "A" or "B"
        conv_id = f"sw{conv_num}"     # e.g. "sw02001"
        files[conv_id][channel] = wav_path

    conversations = []
    for conv_id in sorted(files.keys()):
        if "A" in files[conv_id] and "B" in files[conv_id]:
            conversations.append((conv_id, files[conv_id]["A"], files[conv_id]["B"]))
        else:
            missing = "B" if "A" in files[conv_id] else "A"
            print(f"  WARNING: {conv_id} missing channel {missing}, skipping")

    return conversations


# ===================================================================
# Main processing
# ===================================================================

def process_one_conversation(conv_id, path_a, path_b, mimi, vad_models, resampler_24k):
    """
    Process a single Switchboard conversation: Mimi encode + VAD + shift labels.

    Switchboard audio is 16kHz mono per channel (separate A/B files).
    - Resample to 24kHz for Mimi encoding
    - Use 16kHz directly for Silero VAD

    Optimized: VAD runs on 2 CPU threads in parallel, overlapped with
    Mimi encoding on GPU.
    """
    # 1. Load both channels (16kHz mono)
    audio_a, sr_a = torchaudio.load(str(path_a))  # [1, T]
    audio_b, sr_b = torchaudio.load(str(path_b))  # [1, T]

    assert sr_a == ORIG_SR, f"Expected {ORIG_SR}Hz, got {sr_a}Hz for {path_a}"
    assert sr_b == ORIG_SR, f"Expected {ORIG_SR}Hz, got {sr_b}Hz for {path_b}"

    # Ensure same length (trim to shorter)
    min_len = min(audio_a.shape[1], audio_b.shape[1])
    audio_a = audio_a[:, :min_len]
    audio_b = audio_b[:, :min_len]

    duration_s = min_len / ORIG_SR

    # 2. Resample to 24kHz for Mimi (16kHz is used directly for VAD)
    audio_a_24k = resampler_24k(audio_a)  # [1, T_24k]
    audio_b_24k = resampler_24k(audio_b)  # [1, T_24k]

    # 16kHz numpy for VAD
    audio_a_16k_np = audio_a[0].numpy()
    audio_b_16k_np = audio_b[0].numpy()
    del audio_a, audio_b

    # 3. Run Mimi (GPU) and VAD (CPU) in parallel
    vad_futures = []
    with ThreadPoolExecutor(max_workers=2) as vad_pool:
        # Launch VAD on both channels immediately
        vad_futures.append(
            vad_pool.submit(silero_vad_per_frame, audio_a_16k_np, vad_models[0])
        )
        vad_futures.append(
            vad_pool.submit(silero_vad_per_frame, audio_b_16k_np, vad_models[1])
        )

        # While VAD runs on CPU, do Mimi encoding on GPU
        codes_list = []
        for ch_audio_24k in [audio_a_24k, audio_b_24k]:
            ch_input = ch_audio_24k.unsqueeze(0).cuda()  # [1, 1, T_24k]
            with torch.no_grad():
                codes = mimi.encode(ch_input)  # [1, 8, T_mimi]
            codes = codes[0].T.cpu().numpy().astype(np.int16)  # [T_mimi, 8]
            codes_list.append(codes)
            del ch_input
            torch.cuda.empty_cache()

        # Collect VAD results
        vad_ch0_raw = vad_futures[0].result()
        vad_ch1_raw = vad_futures[1].result()

    del audio_a_24k, audio_b_24k, audio_a_16k_np, audio_b_16k_np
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

    # Also save cleaned VAD at Mimi frame rate
    vad_ch0_mimi = vad_to_mimi_frames(vad_ch0_clean, n_mimi_frames)
    vad_ch1_mimi = vad_to_mimi_frames(vad_ch1_clean, n_mimi_frames)

    # Stats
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
        "vad_ch0_50hz": vad_ch0_raw,
        "vad_ch1_50hz": vad_ch1_raw,
        "duration_s": duration_s,
        "session_id": conv_id,
        "n_shifts_ch0": n_shifts_ch0,
        "n_shifts_ch1": n_shifts_ch1,
        "speech_pct_ch0": speech_pct_ch0,
        "speech_pct_ch1": speech_pct_ch1,
    }


def main():
    parser = argparse.ArgumentParser(description="Process Switchboard -> Mimi codes + shift labels")
    parser.add_argument("--limit", type=int, default=None, help="Process only first N conversations")
    parser.add_argument("--skip-existing", action="store_true", help="Skip already processed sessions")
    args = parser.parse_args()

    print("=" * 70)
    print("Phase 1b-SW: Process Switchboard -> Mimi codebooks + shift labels")
    print("=" * 70)

    # Discover conversations
    print(f"\nScanning {AUDIO_DIR} ...")
    conversations = discover_conversations()
    print(f"  Found {len(conversations)} conversations with paired A/B channels")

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

    # Resampler: 16kHz -> 24kHz for Mimi
    resampler_24k = torchaudio.transforms.Resample(orig_freq=ORIG_SR, new_freq=MIMI_SR)

    # Track stats
    processed = 0
    skipped = 0
    failed = 0
    total_shifts = 0
    total_duration = 0.0
    t0 = time.time()

    conv_list = conversations[:args.limit] if args.limit else conversations
    pbar = tqdm(total=len(conv_list), desc="Processing")

    for conv_id, path_a, path_b in conv_list:
        session_dir = OUTPUT_DIR / conv_id

        if args.skip_existing and (session_dir / "metadata.json").exists():
            skipped += 1
            pbar.update(1)
            continue

        try:
            result = process_one_conversation(
                conv_id, path_a, path_b, mimi, vad_models, resampler_24k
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
                sid=conv_id,
                shifts=f"{n_s0}+{n_s1}",
                speech=f"{sp0:.0f}/{sp1:.0f}%",
                kb=f"{fsize:.0f}",
            )
            tqdm.write(
                f"  [{processed:4d}] {conv_id} "
                f"dur={dur:.0f}s frames={result['codes_ch0'].shape[0]} "
                f"shifts={n_s0}+{n_s1} speech={sp0:.0f}/{sp1:.0f}% "
                f"codes=[{result['codes_ch0'].min()},{result['codes_ch0'].max()}] "
                f"dir={fsize:.0f}KB"
            )

        except Exception as e:
            failed += 1
            tqdm.write(f"  FAILED {conv_id}: {e}")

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
