"""
download_otospeech.py -- Download OtoSpeech to local WAV files, resumable.

otoSpeech is a gated dataset. You must:
  1. Request access at https://huggingface.co/datasets/otoearth/otoSpeech-full-duplex-280h
  2. Set your HuggingFace token via one of:
     - .env file: HF_TOKEN=hf_...
     - Environment variable: export HF_TOKEN=hf_...
     - CLI login: huggingface-cli login

Usage:
    python -m dualturn.data.download_otospeech --output-dir /path/to/otospeech/audio
    python -m dualturn.data.download_otospeech --skip-existing
"""

import argparse
import os
import numpy as np
import soundfile as sf
import torchaudio
from pathlib import Path
from tqdm import tqdm
from datasets import load_dataset, Audio

REPO_ROOT = Path(__file__).resolve().parents[2]

DATASET_NAME = "otoearth/otoSpeech-full-duplex-280h"
ORIG_SR = 48000

DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "otospeech" / "audio"


def _load_hf_token():
    """Load HuggingFace token from .env file or environment."""
    # Check environment first
    token = os.environ.get("HF_TOKEN")
    if token:
        return token

    # Try .env file in repo root
    env_path = REPO_ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line.startswith("HF_TOKEN=") and not line.startswith("#"):
                token = line.split("=", 1)[1].strip().strip('"').strip("'")
                if token and token != "hf_your_token_here":
                    return token

    return None


def main():
    parser = argparse.ArgumentParser(
        description="Download otoSpeech dataset (gated, requires HF access)"
    )
    parser.add_argument("--output-dir",    default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--limit",         type=int, default=None)
    parser.add_argument("--hf-token",      default=None,
                        help="HuggingFace token (overrides .env and HF_TOKEN env var)")
    args = parser.parse_args()

    # Resolve HF token
    token = args.hf_token or _load_hf_token()
    if token:
        print(f"Using HuggingFace token: {token[:8]}...")
    else:
        print("No HF_TOKEN found. If the dataset is gated, download will fail.")
        print("Set your token via: .env file, HF_TOKEN env var, or --hf-token flag.")
        print("See README.md for details.\n")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    existing = {p.stem.replace("_ch0", "") for p in output_dir.glob("*_ch0.wav")}
    print(f"Already downloaded: {len(existing)} sessions")

    ds = load_dataset(DATASET_NAME, split="train", streaming=True, token=token)

    processed, skipped, failed = 0, 0, 0
    pbar = tqdm(ds, desc="Downloading", total=args.limit or 1125)

    for sample in pbar:
        if args.limit and (processed + skipped) >= args.limit:
            break

        session_id = sample["__key__"]

        if args.skip_existing and session_id in existing:
            skipped += 1
            pbar.set_postfix(done=processed, skip=skipped, fail=failed)
            continue

        try:
            audio_samples = sample["flac"].get_all_samples()
            audio = audio_samples.data.numpy()  # [2, T] at 48kHz

            sf.write(str(output_dir / f"{session_id}_ch0.wav"), audio[0], ORIG_SR)
            sf.write(str(output_dir / f"{session_id}_ch1.wav"), audio[1], ORIG_SR)
            processed += 1
        except Exception as e:
            print(f"\n  ERROR {session_id}: {e}")
            failed += 1

        pbar.set_postfix(done=processed, skip=skipped, fail=failed)

    print(f"\nDone: {processed} downloaded, {skipped} skipped, {failed} failed")
    print(f"Total in output dir: {len(list(output_dir.glob('*_ch0.wav')))} sessions")


if __name__ == "__main__":
    main()
