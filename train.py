"""
Training script for turn-taking model.

Usage:
    python train.py --config configs/stage2.yaml
    python train.py --config configs/stage3.yaml
    python train.py --config configs/stage3.yaml --resume
"""

import argparse
import torch
from pathlib import Path
import sys
import os

os.environ.setdefault("PYTHONUNBUFFERED", "1")
sys.stdout.reconfigure(line_buffering=True)

from dualturn.config.base_config import ExperimentConfig
from dualturn.utils.trainer import Trainer


def main():
    parser = argparse.ArgumentParser(description="Train turn-taking model")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config file (e.g., configs/stage2.yaml)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from latest checkpoint in checkpoint_dir",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Override root directory for all data paths in the config "
             "(e.g. --data-root /mnt/data). Useful when your processed data "
             "lives outside the repo without editing any YAML files.",
    )
    args = parser.parse_args()

    # Load config
    print("=" * 70)
    print("Turn-Taking Model Training")
    print("=" * 70)
    print(f"\nLoading config: {args.config}")
    config = ExperimentConfig.from_yaml(args.config)

    # Override data paths if --data-root is provided
    if args.data_root:
        data_root = Path(args.data_root)
        print(f"Data root override: {data_root}")
        dc = config.data
        _path_fields = [
            "processed_dir", "splits_path", "metadata_path",
            "swb_processed_dir", "swb_splits_path",
            "oto_processed_dir", "oto_splits_path", "oto_metadata_path",
        ]
        for field in _path_fields:
            val = getattr(dc, field, None)
            if val:
                # Replace only the leading path component (e.g. "data/foo" -> "<root>/foo")
                rel = Path(val).name if Path(val).parts[0] == "data" else Path(val)
                new_val = str(data_root / Path(val).relative_to(Path(val).parts[0]))
                setattr(dc, field, new_val)

    # Setup directories
    Path(config.training.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(config.training.log_dir).mkdir(parents=True, exist_ok=True)

    # Print config summary
    print(f"\nExperiment: {config.training.experiment_name}")
    print(f"Stage: {config.training.stage}")
    print(f"Learning rate: {config.training.learning_rate}")
    print(f"Batch size: {config.training.batch_size}")
    print(f"Epochs: {config.training.num_epochs}")
    w_eot = getattr(config.training, 'weight_eot', 0.0)
    w_hold = getattr(config.training, 'weight_hold', 0.0)
    w_bot = getattr(config.training, 'weight_bot', 0.0)
    w_bc = getattr(config.training, 'weight_bc', 0.0)
    if w_eot > 0:
        print(f"Task weights (v3): eot={w_eot}, hold={w_hold}, bot={w_bot}, bc={w_bc}, "
              f"vad={config.training.weight_vad}, fvad={config.training.weight_fvad}, "
              f"codebook={config.training.weight_codebook}")
    else:
        print(f"Loss weights: end={config.training.weight_end}, start={config.training.weight_start}, codebook={config.training.weight_codebook}")
    if config.training.stage == "stage2_dual_task":
        print(f"Mode: dual_task (audio + ASR text)")
        print(f"Text weight: {config.training.weight_text}")
        cb_w = getattr(config.training, 'codebook_weights', None)
        print(f"Codebook weights: {cb_w if cb_w else 'equal'}")
        print(f"Audio adapter: {getattr(config.model, 'use_audio_adapter', False)}")
    elif config.training.stage in ("stage3", "linear_probe"):
        print(f"Label mode: {config.training.label_mode}")
        print(f"Balanced sampling: {config.data.balanced_sampling} (ratio={config.data.shift_oversample_ratio}x)")
        print(f"Dynamic windowing: {config.data.dynamic_window_sampling}")
    print(f"Mixed precision: {config.training.mixed_precision}")
    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Check for resume
    if args.resume:
        resume_path = Path(config.training.checkpoint_dir) / "latest.pt"
        if resume_path.exists():
            print(f"\n[WARNING] Resuming from: {resume_path}")
        else:
            print(f"\n[WARNING] --resume specified but no checkpoint found at {resume_path}")
            print("    Starting from scratch")

    # Initialize trainer
    print("\n" + "=" * 70)
    trainer = Trainer(config)
    trainer.setup()

    # Train
    print("=" * 70)
    print("Starting training")
    print("=" * 70)

    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\n\n[WARNING] Training interrupted by user")
        print("Saving checkpoint...")
        trainer._save_checkpoint("interrupted.pt")
        print("[OK] Checkpoint saved: interrupted.pt")
    except Exception as e:
        print(f"\n\n[FAIL] Training failed with error:")
        print(f"   {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    print("\n" + "=" * 70)
    print("[Done] Training complete!")
    print(f"Best metric: {trainer.best_metric:.4f}")
    print(f"Checkpoints saved to: {config.training.checkpoint_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
