"""
Extract Mimi encoder continuous features and add to existing .npz files.

Runs the Mimi encoder pipeline (encoder -> transformer -> downsample) on raw audio
to produce [T, 512] continuous features per channel. Saves these alongside the
existing discrete codes in the .npz files.

New keys added to each .npz:
  - mimi_feat_ch0: [T, 512] float16 -- Mimi encoder features for channel 0
  - mimi_feat_ch1: [T, 512] float16 -- Mimi encoder features for channel 1

Usage:
  # otoSpeech (streams from HuggingFace):
  python -m dualturn.data.extract_mimi_features --dataset otospeech --skip-existing

  # Switchboard (local WAV files):
  python -m dualturn.data.extract_mimi_features --dataset switchboard --skip-existing

  # Quick test:
  python -m dualturn.data.extract_mimi_features --dataset otospeech --limit 5
"""

import argparse
import time
import numpy as np
import torch
import torchaudio
from pathlib import Path
from tqdm import tqdm

MIMI_SR = 24000
ORIG_SR_OTOSPEECH = 48000
ORIG_SR_SWITCHBOARD = 16000

REPO_ROOT = Path(__file__).resolve().parents[2]
OTOSPEECH_DIR = REPO_ROOT / "data" / "otospeech_processed_npy"
SWITCHBOARD_DIR = REPO_ROOT / "data" / "switchboard_processed_npy"
SWITCHBOARD_AUDIO = REPO_ROOT / "data" / "switchboard" / "audio_wav"
OTOSPEECH_DATASET = "otoearth/otoSpeech-full-duplex-280h"


def load_mimi_encoder(device="cuda"):
    """Load Mimi model from HuggingFace transformers for encoder access."""
    from transformers import MimiModel
    mimi = MimiModel.from_pretrained("kyutai/mimi")
    mimi.to(device).eval()
    return mimi


MAX_CHUNK_SAMPLES = 24000 * 300  # 300s (5 min) at 24kHz per chunk to avoid OOM


@torch.no_grad()
def _encode_chunk(mimi, audio_chunk, device):
    """Encode a single audio chunk through Mimi encoder pipeline."""
    audio = audio_chunk.unsqueeze(0).unsqueeze(0).to(device)  # [1, 1, samples]
    enc = mimi.encoder(audio)
    enc_t = mimi.encoder_transformer(enc.transpose(1, 2))
    if hasattr(enc_t, 'last_hidden_state'):
        enc_t = enc_t.last_hidden_state
    ds = mimi.downsample(enc_t.transpose(1, 2))
    return ds.squeeze(0).T.cpu()  # [T_chunk, 512]


@torch.no_grad()
def extract_encoder_features(mimi, audio_24k_mono, device="cuda"):
    """Run Mimi encoder pipeline to get continuous features.

    Chunks long audio to avoid OOM on very long conversations.

    Args:
        audio_24k_mono: [samples] numpy array or tensor, mono 24kHz
    Returns:
        features: [T, 512] numpy array (float16)
    """
    if isinstance(audio_24k_mono, np.ndarray):
        audio_24k_mono = torch.from_numpy(audio_24k_mono).float()

    total_samples = audio_24k_mono.shape[0]

    if total_samples <= MAX_CHUNK_SAMPLES:
        features = _encode_chunk(mimi, audio_24k_mono, device)
    else:
        chunks = []
        for start in range(0, total_samples, MAX_CHUNK_SAMPLES):
            end = min(start + MAX_CHUNK_SAMPLES, total_samples)
            chunk_feat = _encode_chunk(mimi, audio_24k_mono[start:end], device)
            chunks.append(chunk_feat)
            torch.cuda.empty_cache()
        features = torch.cat(chunks, dim=0)

    return features.numpy().astype(np.float16)


def process_otospeech(mimi, device, limit=None, skip_existing=True):
    """Stream otoSpeech from HF and extract features."""
    from datasets import load_dataset

    resampler = torchaudio.transforms.Resample(orig_freq=ORIG_SR_OTOSPEECH, new_freq=MIMI_SR)

    print(f"Loading otoSpeech dataset (streaming)...")
    ds = load_dataset(OTOSPEECH_DATASET, split="train", streaming=True)

    processed, skipped, failed = 0, 0, 0
    total = limit or 1125
    pbar = tqdm(total=total, desc="otoSpeech features")

    for sample in ds:
        if limit and processed + skipped >= limit:
            break

        session_id = sample["__key__"]
        session_dir = OTOSPEECH_DIR / session_id

        if not session_dir.exists():
            skipped += 1
            pbar.update(1)
            continue

        if skip_existing and (session_dir / "mimi_feat_ch0.npy").exists():
            skipped += 1
            pbar.update(1)
            continue

        try:
            audio_samples = sample["flac"].get_all_samples()
            audio_48k = audio_samples.data  # [2, T] at 48kHz
            audio_24k = resampler(audio_48k)  # [2, T_24k]
            del audio_48k

            feat_ch0 = extract_encoder_features(mimi, audio_24k[0], device)
            feat_ch1 = extract_encoder_features(mimi, audio_24k[1], device)
            del audio_24k

            codes_ch0 = np.load(session_dir / "codes_ch0.npy")
            expected_T = codes_ch0.shape[0]
            T = min(feat_ch0.shape[0], feat_ch1.shape[0], expected_T)

            np.save(session_dir / "mimi_feat_ch0.npy", feat_ch0[:T])
            np.save(session_dir / "mimi_feat_ch1.npy", feat_ch1[:T])
            processed += 1

        except Exception as e:
            print(f"\n  ERROR {session_id}: {e}")
            failed += 1

        torch.cuda.empty_cache()
        pbar.update(1)

    pbar.close()
    print(f"\n  Done: {processed} processed, {skipped} skipped, {failed} failed")


def process_switchboard(mimi, device, limit=None, skip_existing=True):
    """Load Switchboard WAVs and extract features."""
    resampler = torchaudio.transforms.Resample(orig_freq=ORIG_SR_SWITCHBOARD, new_freq=MIMI_SR)

    session_dirs = sorted([d for d in SWITCHBOARD_DIR.iterdir() if d.is_dir()])
    if limit:
        session_dirs = session_dirs[:limit]

    print(f"Processing {len(session_dirs)} Switchboard conversations...")
    processed, skipped, failed = 0, 0, 0

    for session_dir in tqdm(session_dirs, desc="Switchboard features"):
        conv_id = session_dir.name

        if skip_existing and (session_dir / "mimi_feat_ch0.npy").exists():
            skipped += 1
            continue

        num = conv_id.replace("sw", "")
        wav_a = SWITCHBOARD_AUDIO / f"sw{num}A.wav"
        wav_b = SWITCHBOARD_AUDIO / f"sw{num}B.wav"

        if not wav_a.exists() or not wav_b.exists():
            skipped += 1
            continue

        try:
            audio_a, sr_a = torchaudio.load(str(wav_a))  # [1, samples]
            audio_b, sr_b = torchaudio.load(str(wav_b))

            audio_a_24k = resampler(audio_a.squeeze(0))
            audio_b_24k = resampler(audio_b.squeeze(0))

            feat_ch0 = extract_encoder_features(mimi, audio_a_24k, device)
            feat_ch1 = extract_encoder_features(mimi, audio_b_24k, device)
            del audio_a, audio_b, audio_a_24k, audio_b_24k

            codes_ch0 = np.load(session_dir / "codes_ch0.npy")
            expected_T = codes_ch0.shape[0]
            T = min(feat_ch0.shape[0], feat_ch1.shape[0], expected_T)

            np.save(session_dir / "mimi_feat_ch0.npy", feat_ch0[:T])
            np.save(session_dir / "mimi_feat_ch1.npy", feat_ch1[:T])
            processed += 1

        except Exception as e:
            print(f"\n  ERROR {conv_id}: {e}")
            failed += 1

        torch.cuda.empty_cache()

    print(f"\n  Done: {processed} processed, {skipped} skipped, {failed} failed")


def verify(dataset):
    """Verify a few session directories have the expected npy files."""
    data_dir = OTOSPEECH_DIR if dataset == "otospeech" else SWITCHBOARD_DIR
    session_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])[:5]
    print(f"\nVerifying {len(session_dirs)} sessions from {data_dir.name}:")
    for d in session_dirs:
        has_feat = (d / "mimi_feat_ch0.npy").exists()
        if has_feat:
            codes_T = np.load(d / "codes_ch0.npy").shape[0]
            feat = np.load(d / "mimi_feat_ch0.npy")
            feat_T, feat_dim = feat.shape
            print(f"  {d.name}: codes_T={codes_T}, feat_T={feat_T}, feat_dim={feat_dim}, "
                  f"dtype={feat.dtype}, match={codes_T == feat_T}")
        else:
            print(f"  {d.name}: NO mimi features")


def main():
    parser = argparse.ArgumentParser(description="Extract Mimi encoder features")
    parser.add_argument("--dataset", required=True, choices=["otospeech", "switchboard", "both"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    if args.verify_only:
        if args.dataset in ("otospeech", "both"):
            verify("otospeech")
        if args.dataset in ("switchboard", "both"):
            verify("switchboard")
        return

    print("=" * 70)
    print("Extract Mimi Encoder Features")
    print("=" * 70)

    print("\nLoading Mimi model...")
    mimi = load_mimi_encoder(args.device)

    if args.dataset in ("otospeech", "both"):
        process_otospeech(mimi, args.device, args.limit, args.skip_existing)

    if args.dataset in ("switchboard", "both"):
        process_switchboard(mimi, args.device, args.limit, args.skip_existing)


if __name__ == "__main__":
    main()
