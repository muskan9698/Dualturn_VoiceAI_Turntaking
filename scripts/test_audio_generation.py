"""
Test audio generation: decode predicted codebook tokens with Mimi.

During training, the model predicts next-frame codebook tokens via the depth
predictor. This script simply:
  1. Loads a model checkpoint
  2. Runs a forward pass on a val sample (same as training does)
  3. Takes the argmax of the predicted logits -> codebook indices
  4. Decodes those indices with Mimi -> audio
  5. Also decodes the ground-truth codes for comparison

Usage:
    python scripts/test_audio_generation.py \
        --checkpoint checkpoints/test/stage1/best.pt \
        --data-root /path/to/data \
        --output-dir /tmp/gen_test
"""

import argparse
import sys
import torch
import torchaudio
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from dualturn.model.model import TurnTakingModel
from dualturn.data.dataset import OtoSpeechDataset

MIMI_SR = 24_000


def load_model(checkpoint_path, device):
    print(f"[1/4] Loading model from {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = ckpt.get("config", {})
    model_cfg = config.get("model", {}) if isinstance(config, dict) else {}

    model = TurnTakingModel(
        qwen_model_name=model_cfg.get("qwen_model_name", "Qwen/Qwen2.5-0.5B"),
        lora_r=model_cfg.get("lora_r", 16),
        lora_alpha=model_cfg.get("lora_alpha", 32),
        input_mode=model_cfg.get("input_mode", "continuous"),
        use_audio_adapter=model_cfg.get("use_audio_adapter", True),
    )
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state, strict=False)
    model = model.to(device).eval()
    print(f"  Model loaded on {device}")
    return model


def load_mimi():
    print(f"[2/4] Loading Mimi decoder on CPU")
    from moshi.models.loaders import get_mimi, MIMI_NAME, DEFAULT_REPO
    import huggingface_hub
    mimi_path = huggingface_hub.hf_hub_download(DEFAULT_REPO, MIMI_NAME)
    mimi = get_mimi(mimi_path, device="cpu")
    mimi.eval()
    return mimi


def decode_codes(mimi, codes):
    """Decode [1, T, 8] codebook indices -> [T_samples] audio on CPU."""
    c = codes.cpu().long().permute(0, 2, 1)  # [1, 8, T]
    with torch.no_grad():
        audio = mimi.decode(c)
    if audio.dim() == 3:
        audio = audio.squeeze(1)
    return audio.squeeze(0)  # [T_samples]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", default="/tmp/gen_test")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mimi = load_mimi()
    model = load_model(args.checkpoint, device)

    # Load a val sample with mimi features + codes
    print(f"[3/4] Loading val sample")
    ds = OtoSpeechDataset(
        split="val",
        window_frames=125,  # 10s
        processed_dir=str(Path(args.data_root) / "otospeech_processed"),
        splits_path=str(Path(args.data_root) / "splits.json"),
        metadata_path=str(Path(args.data_root) / "otospeech_metadata.json"),
        use_mimi_features=True,
    )

    # Find a sample with actual speech (not silence)
    sample = None
    for i in range(min(len(ds), 50)):
        s = ds[i]
        if "mimi_feat_ch0" not in s:
            continue
        vad0 = s.get("vad_ch0", torch.zeros(1))
        vad1 = s.get("vad_ch1", torch.zeros(1))
        speech_ratio = ((vad0 > 0.5).float().mean() + (vad1 > 0.5).float().mean()) / 2
        if speech_ratio > 0.3:  # at least 30% speech
            print(f"  Using sample {i} (speech ratio: {speech_ratio:.1%})")
            sample = s
            break
    if sample is None:
        sample = ds[0]
        print(f"  No high-speech sample found, using sample 0")
    mf0 = sample["mimi_feat_ch0"].unsqueeze(0).to(device)  # [1, T, 512]
    mf1 = sample["mimi_feat_ch1"].unsqueeze(0).to(device)
    codes_ch0 = sample["codes_ch0"].unsqueeze(0).to(device)  # [1, T, 8]
    codes_ch1 = sample["codes_ch1"].unsqueeze(0).to(device)
    T = mf0.shape[1]
    print(f"  Sample: T={T} frames ({T/12.5:.1f}s)")

    # Forward pass — same as training does
    print(f"[4/4] Running model forward pass + decoding")
    with torch.no_grad():
        outputs = model(
            codes_ch0=codes_ch0, codes_ch1=codes_ch1,
            mode="codebook",
            mimi_feat_ch0=mf0, mimi_feat_ch1=mf1,
        )

    # outputs["logits_ch0"]: [1, T-1, 8, 2049]
    pred_codes_ch0 = outputs["logits_ch0"].argmax(dim=-1)  # [1, T-1, 8]
    pred_codes_ch1 = outputs["logits_ch1"].argmax(dim=-1)

    print(f"  Predicted codes shape: {pred_codes_ch0.shape}")
    print(f"  GT codes shape: {codes_ch0.shape}")

    # Decode ground truth
    gt_audio0 = decode_codes(mimi, codes_ch0)
    gt_audio1 = decode_codes(mimi, codes_ch1)
    min_len = min(gt_audio0.shape[0], gt_audio1.shape[0])
    gt_stereo = torch.stack([gt_audio0[:min_len], gt_audio1[:min_len]], dim=0)
    torchaudio.save(str(out_dir / "ground_truth.wav"), gt_stereo, MIMI_SR)
    print(f"  Saved: ground_truth.wav ({min_len/MIMI_SR:.2f}s stereo)")

    # Decode predicted
    pred_audio0 = decode_codes(mimi, pred_codes_ch0)
    pred_audio1 = decode_codes(mimi, pred_codes_ch1)
    min_len = min(pred_audio0.shape[0], pred_audio1.shape[0])
    pred_stereo = torch.stack([pred_audio0[:min_len], pred_audio1[:min_len]], dim=0)
    torchaudio.save(str(out_dir / "predicted.wav"), pred_stereo, MIMI_SR)
    print(f"  Saved: predicted.wav ({min_len/MIMI_SR:.2f}s stereo)")

    print(f"\n[OK] Audio generation test passed!")
    print(f"  Output: {out_dir}/")
    print(f"  Compare ground_truth.wav vs predicted.wav")


if __name__ == "__main__":
    main()
