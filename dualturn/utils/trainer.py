"""
Main training loop for turn-taking model.

Supports both Stage 2 (codebook prediction) and Stage 3 (shift classification).
"""

import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional
from tqdm import tqdm

from dualturn.config.base_config import ExperimentConfig
from dualturn.model import TurnTakingModel
from dualturn.data.dataset import OtoSpeechDataset
from dualturn.utils.metrics import compute_shift_f1, compute_event_auc, compute_perplexity
from dualturn.model.losses import per_codebook_losses
from dualturn.utils.checkpoint import save_checkpoint, load_checkpoint


class Trainer:
    """
    Unified trainer for Stage 2 and Stage 3.

    Features:
    - Config-driven (loads from YAML)
    - Supports bf16 mixed precision
    - Gradient accumulation
    - Early stopping
    - WandB logging (optional)
    - Checkpoint save/load/resume
    """

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Components (initialized in setup())
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.train_loader = None
        self.val_loader = None

        # Training state
        self.global_step = 0
        self.current_epoch = 0
        self.best_metric = float('inf')
        self.patience_counter = 0

        # Logging
        self.use_wandb = False

    def setup(self):
        """Initialize all components."""
        print("Setting up trainer...")
        self._setup_mimi_decoder()
        self._setup_model()
        # Re-init cuBLAS AFTER all model loading — transformers/PEFT/Mimi loading
        # corrupts cuBLAS handles for certain matrix sizes (e.g. 512x512).
        if torch.cuda.is_available():
            _w = torch.randn(512, 512, device="cuda")
            _x = torch.randn(1, 512, device="cuda")
            _ = _x @ _w
            torch.cuda.synchronize()
            del _w, _x, _
        self._setup_data()
        self._setup_optimizer()
        self._setup_scheduler()
        self._setup_logger()
        print("[OK] Setup complete\n")

    def _setup_model(self):
        """Initialize model and load checkpoints if needed."""
        print("  Initializing model...")
        fvad_bins = getattr(self.config.training, 'fvad_bins', [3, 6, 12, 25])
        backbone_type = getattr(self.config.model, 'backbone_type', 'qwen')
        input_mode = getattr(self.config.model, 'input_mode', 'discrete')
        self.model = TurnTakingModel(
            qwen_model_name=self.config.model.qwen_model_name,
            lora_r=self.config.model.lora_r,
            lora_alpha=self.config.model.lora_alpha,
            lora_dropout=self.config.model.lora_dropout,
            lora_target_modules=getattr(self.config.model, 'lora_target_modules', None),
            depth_dim=self.config.model.depth_dim,
            num_fvad_bins=len(fvad_bins),
            probe_layer=getattr(self.config.model, 'probe_layer', None),
            backbone_type=backbone_type,
            lstm_hidden_dim=getattr(self.config.model, 'lstm_hidden_dim', 512),
            lstm_num_layers=getattr(self.config.model, 'lstm_num_layers', 2),
            lstm_dropout=getattr(self.config.model, 'lstm_dropout', 0.1),
            lstm_bidirectional=getattr(self.config.model, 'lstm_bidirectional', True),
            random_init=getattr(self.config.model, 'random_init', False),
            transformer_num_layers=getattr(self.config.model, 'transformer_num_layers', 10),
            transformer_num_heads=getattr(self.config.model, 'transformer_num_heads', 14),
            transformer_ff_dim=getattr(self.config.model, 'transformer_ff_dim', 3584),
            transformer_dropout=getattr(self.config.model, 'transformer_dropout', 0.1),
            input_mode=input_mode,
            mimi_feat_dim=getattr(self.config.model, 'mimi_feat_dim', 512),
            use_audio_adapter=getattr(self.config.model, 'use_audio_adapter', False),
            audio_adapter_heads=getattr(self.config.model, 'audio_adapter_heads', 8),
            audio_adapter_ff_dim=getattr(self.config.model, 'audio_adapter_ff_dim', 2048),
            audio_adapter_dropout=getattr(self.config.model, 'audio_adapter_dropout', 0.1),
            head_type=getattr(self.config.model, 'head_type', 'linear'),
            head_hidden_dim=getattr(self.config.model, 'head_hidden_dim', 256),
            head_dropout=getattr(self.config.model, 'head_dropout', 0.1),
            per_task_layer_attention=getattr(self.config.model, 'per_task_layer_attention', False),
            per_codebook_heads=getattr(self.config.model, 'per_codebook_heads', False),
        )

        # Check for resumption checkpoint
        full_finetune = getattr(self.config.training, 'full_finetune', False)
        is_dual_task_ft = full_finetune and self.config.training.stage == "stage2_dual_task"
        resume_path = Path(self.config.training.checkpoint_dir) / "latest.pt"

        if resume_path.exists():
            if is_dual_task_ft:
                # Resume from merged checkpoint: merge LoRA first (B=0, adds
                # nothing) so state_dict keys match, then load weights.
                print(f"  Resuming full-finetune from merged checkpoint: {resume_path}")
                if hasattr(self.model.backbone, 'merge_lora'):
                    self.model.backbone.merge_lora()
                state = load_checkpoint(str(resume_path), self.model, device=self.device)
            else:
                print(f"  Resuming from checkpoint: {resume_path}")
                state = load_checkpoint(str(resume_path), self.model, device=self.device)
            self.global_step = state["global_step"]
            self.current_epoch = state["epoch"]
            self.best_metric = state["best_metric"]

        elif is_dual_task_ft:
            # First run: load LoRA checkpoint (keys match peft model), then merge
            stage2_ckpt = getattr(self.config.training, 'stage2_checkpoint', None)
            if stage2_ckpt and Path(stage2_ckpt).exists():
                print(f"  Loading LoRA checkpoint for full finetune: {stage2_ckpt}")
                state = load_checkpoint(stage2_ckpt, self.model, device=self.device)
                self.global_step = state["global_step"]
                self.current_epoch = 0
                self.best_metric = float('inf')
            else:
                raise ValueError(f"Full finetune requires stage2_checkpoint, not found: {stage2_ckpt}")

        # Or load Stage 2 checkpoint for Stage 3
        elif self.config.training.stage in ("stage3", "linear_probe", "full_finetune", "lstm_baseline"):
            stage2_ckpt = self.config.training.stage2_checkpoint
            if stage2_ckpt and Path(stage2_ckpt).exists():
                print(f"  Loading Stage 2 checkpoint: {stage2_ckpt}")
                # Detect merged (full-finetune) checkpoint by checking keys
                ckpt_keys = torch.load(stage2_ckpt, map_location="cpu", weights_only=False)["model_state_dict"].keys()
                is_merged = not any("lora" in k or "base_layer" in k for k in ckpt_keys)
                if is_merged and hasattr(self.model.backbone, 'merge_lora'):
                    print(f"  Detected merged checkpoint -- merging LoRA before loading")
                    self.model.backbone.merge_lora()
                load_checkpoint(
                    stage2_ckpt,
                    self.model,
                    optimizer=None,
                    scheduler=None,
                    device=self.device,
                )
            else:
                print(f"  Warning: Stage 3 but no Stage 2 checkpoint found at {stage2_ckpt}")

        # Apply stage-specific freezing
        if is_dual_task_ft:
            self.model.freeze_for_stage("stage2_dual_task_ft")
        else:
            self.model.freeze_for_stage(stage=self.config.training.stage)

        # Move to device
        self.model.to(self.device)

        # Report trainable params
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        print(f"  Trainable parameters: {trainable:,} / {total:,} ({trainable/total*100:.1f}%)")

    def _setup_data(self):
        """Initialize dataloaders."""
        print("  Loading datasets...")

        if self.config.training.stage == "stage2_dual_task":
            self._setup_data_dual_task()
            return

        label_mode = getattr(self.config.training, 'label_mode', 'start_end')
        use_mimi_features = getattr(self.config.model, 'input_mode', 'discrete') == 'continuous'

        extra_datasets = self._build_extra_datasets_list()

        train_ds = OtoSpeechDataset(
            split="train",
            window_frames=self.config.data.window_frames,
            hop_frames=self.config.data.hop_frames_train,
            augment=True,
            soft_labels=self.config.data.soft_labels,
            sigma_before=self.config.data.sigma_before,
            sigma_after=self.config.data.sigma_after,
            dynamic_window_sampling=self.config.data.dynamic_window_sampling,
            processed_dir=self.config.data.processed_dir,
            splits_path=self.config.data.splits_path,
            metadata_path=self.config.data.metadata_path,
            label_mode=label_mode,
            use_mimi_features=use_mimi_features,
            event_label_width=getattr(self.config.data, 'event_label_width', 1),
            extra_datasets=extra_datasets,
        )

        val_ds = OtoSpeechDataset(
            split="val",
            window_frames=self.config.data.window_frames,
            hop_frames=self.config.data.hop_frames_val,
            augment=False,
            soft_labels=self.config.data.soft_labels,
            sigma_before=self.config.data.sigma_before,
            sigma_after=self.config.data.sigma_after,
            dynamic_window_sampling=False,
            processed_dir=self.config.data.processed_dir,
            splits_path=self.config.data.splits_path,
            metadata_path=self.config.data.metadata_path,
            label_mode=label_mode,
            use_mimi_features=use_mimi_features,
            event_label_width=getattr(self.config.data, 'event_label_width', 1),
            extra_datasets=extra_datasets,
        )

        # Balanced sampling for training (if enabled)
        train_sampler = None
        train_shuffle = True
        if self.config.data.balanced_sampling:
            print(f"  Using balanced sampling (ratio={self.config.data.shift_oversample_ratio}x)")
            train_sampler = train_ds.get_balanced_sampler(self.config.data.shift_oversample_ratio)
            train_shuffle = False

        # Create dataloaders
        self.train_loader = DataLoader(
            train_ds,
            batch_size=self.config.training.batch_size,
            shuffle=train_shuffle,
            sampler=train_sampler,
            num_workers=self.config.training.num_workers,
            pin_memory=self.config.training.pin_memory,
            drop_last=True,
        )

        self.val_loader = DataLoader(
            val_ds,
            batch_size=self.config.training.batch_size,
            shuffle=False,
            num_workers=self.config.training.num_workers,
            pin_memory=self.config.training.pin_memory,
            drop_last=False,
        )

        self.train_dataset = train_ds
        print(f"  Train: {len(train_ds)} windows, {len(self.train_loader)} batches")
        print(f"  Val:   {len(val_ds)} windows, {len(self.val_loader)} batches")

        weight_text = getattr(self.config.training, 'weight_text', 0.0)
        if weight_text > 0:
            self._setup_text_regularization()

    def _setup_text_regularization(self):
        """Set up SWB text dataloader for language-modeling regularization during Stage 3."""
        from dualturn.data.dual_task_dataset import SWBDualTaskDataset, DualTaskCollator

        text_batch = max(1, self.config.training.batch_size // 2)
        swb_train = SWBDualTaskDataset(
            split="train",
            window_frames=self.config.data.window_frames,
            hop_frames=self.config.data.hop_frames_train,
            augment=True,
            tokenizer_name=self.config.model.qwen_model_name,
            processed_dir=getattr(self.config.data, 'swb_processed_dir', None),
            splits_path=getattr(self.config.data, 'swb_splits_path', None),
        )
        self.text_train_loader = DataLoader(
            swb_train, batch_size=text_batch, shuffle=True,
            num_workers=2, pin_memory=True,
            collate_fn=DualTaskCollator(), drop_last=True,
        )
        self._text_iter = None
        print(f"  Text regularization: {len(swb_train)} SWB windows, batch={text_batch}")

    def _next_text_batch(self):
        """Get next batch from the text regularization loader, cycling on exhaustion."""
        if self._text_iter is None:
            self._text_iter = iter(self.text_train_loader)
        try:
            return next(self._text_iter)
        except StopIteration:
            self._text_iter = iter(self.text_train_loader)
            return next(self._text_iter)

    def _build_extra_datasets_list(self):
        """Build list of extra dataset configs from data config (e.g. Switchboard)."""
        extra = []
        swb_dir = getattr(self.config.data, 'swb_processed_dir', None)
        swb_splits = getattr(self.config.data, 'swb_splits_path', None)
        if swb_dir and swb_splits:
            extra.append({
                "processed_dir": swb_dir,
                "splits_path": swb_splits,
                "metadata_path": "/dev/null",
            })
        return extra or None

    def _setup_data_dual_task(self):
        """Initialize SWB + Oto DataLoaders for dual-task Stage 2."""
        from dualturn.data.dual_task_dataset import (
            SWBDualTaskDataset, DualTaskCollator,
            LengthBucketedSampler, create_oto_dataloader, WINDOW_FRAMES,
        )
        collator = DualTaskCollator()
        batch_size = self.config.training.batch_size

        swb_train_ds = SWBDualTaskDataset(
            split="train",
            window_frames=self.config.data.window_frames,
            hop_frames=getattr(self.config.data, 'hop_frames_train', 75),
            augment=True,
            max_text_tokens=getattr(self.config.data, 'max_text_tokens', 512),
            processed_dir=getattr(self.config.data, 'swb_processed_dir', None),
            splits_path=getattr(self.config.data, 'swb_splits_path', None),
        )
        total_lengths = WINDOW_FRAMES + swb_train_ds.approx_text_lengths
        swb_sampler = LengthBucketedSampler(total_lengths, batch_size=batch_size)
        self.swb_train_loader = DataLoader(
            swb_train_ds, batch_size=batch_size, sampler=swb_sampler,
            num_workers=self.config.training.num_workers,
            pin_memory=self.config.training.pin_memory,
            collate_fn=collator, drop_last=True,
        )

        oto_train_ds = OtoSpeechDataset(
            split="train",
            window_frames=self.config.data.window_frames,
            hop_frames=getattr(self.config.data, 'hop_frames_train', 75),
            augment=True,
            soft_labels=self.config.data.soft_labels,
            sigma_before=self.config.data.sigma_before,
            sigma_after=self.config.data.sigma_after,
            processed_dir=getattr(self.config.data, 'oto_processed_dir', 'data/otospeech_processed_npy'),
            splits_path=getattr(self.config.data, 'oto_splits_path', 'data/splits.json'),
            metadata_path=getattr(self.config.data, 'oto_metadata_path', 'data/otospeech_metadata.json'),
            label_mode="start_end",
            use_mimi_features=True,
        )
        self.oto_train_loader = DataLoader(
            oto_train_ds, batch_size=batch_size, shuffle=True,
            num_workers=self.config.training.num_workers,
            pin_memory=self.config.training.pin_memory,
            collate_fn=collator, drop_last=True,
        )

        swb_val_ds = SWBDualTaskDataset(
            split="val",
            window_frames=self.config.data.window_frames,
            hop_frames=getattr(self.config.data, 'hop_frames_val', 375),
            augment=False,
            max_text_tokens=getattr(self.config.data, 'max_text_tokens', 512),
            processed_dir=getattr(self.config.data, 'swb_processed_dir', None),
            splits_path=getattr(self.config.data, 'swb_splits_path', None),
        )
        self.swb_val_loader = DataLoader(
            swb_val_ds, batch_size=batch_size, shuffle=False,
            num_workers=self.config.training.num_workers,
            pin_memory=self.config.training.pin_memory,
            collate_fn=collator, drop_last=False,
        )

        oto_val_ds = OtoSpeechDataset(
            split="val",
            window_frames=self.config.data.window_frames,
            hop_frames=getattr(self.config.data, 'hop_frames_val', 375),
            augment=False,
            soft_labels=self.config.data.soft_labels,
            sigma_before=self.config.data.sigma_before,
            sigma_after=self.config.data.sigma_after,
            processed_dir=getattr(self.config.data, 'oto_processed_dir', 'data/otospeech_processed_npy'),
            splits_path=getattr(self.config.data, 'oto_splits_path', 'data/splits.json'),
            metadata_path=getattr(self.config.data, 'oto_metadata_path', 'data/otospeech_metadata.json'),
            label_mode="start_end",
            use_mimi_features=True,
        )
        self.oto_val_loader = DataLoader(
            oto_val_ds, batch_size=batch_size, shuffle=False,
            num_workers=self.config.training.num_workers,
            pin_memory=self.config.training.pin_memory,
            collate_fn=collator, drop_last=False,
        )

        self.train_loader = None  # sentinel -- dual-task uses alternating loaders
        self.val_loader = self.swb_val_loader  # primary validation

        print(f"  SWB train: {len(swb_train_ds)} windows, {len(self.swb_train_loader)} batches")
        print(f"  Oto train: {len(oto_train_ds)} windows, {len(self.oto_train_loader)} batches")
        print(f"  SWB val:   {len(swb_val_ds)} windows, {len(self.swb_val_loader)} batches")
        print(f"  Oto val:   {len(oto_val_ds)} windows, {len(self.oto_val_loader)} batches")

    def _setup_optimizer(self):
        """Initialize optimizer."""
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]

        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.config.training.learning_rate,
            betas=(self.config.training.adam_beta1, self.config.training.adam_beta2),
            eps=self.config.training.adam_eps,
            weight_decay=self.config.training.weight_decay,
        )

        # Load optimizer state if resuming
        resume_path = Path(self.config.training.checkpoint_dir) / "latest.pt"
        if resume_path.exists():
            checkpoint = torch.load(resume_path, map_location=self.device, weights_only=False)
            try:
                self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                print(f"  Optimizer state restored")
            except (ValueError, RuntimeError) as e:
                print(f"  Optimizer state mismatch (model architecture changed), reinitializing optimizer: {e}")

    def _setup_scheduler(self):
        """Initialize learning rate scheduler."""
        total_steps = self._calculate_total_steps()

        if self.config.training.scheduler_type == "cosine":
            from transformers import get_cosine_schedule_with_warmup
            self.scheduler = get_cosine_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=self.config.training.warmup_steps,
                num_training_steps=total_steps,
            )
        elif self.config.training.scheduler_type == "linear":
            from transformers import get_linear_schedule_with_warmup
            self.scheduler = get_linear_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=self.config.training.warmup_steps,
                num_training_steps=total_steps,
            )
        elif self.config.training.scheduler_type == "constant":
            self.scheduler = None
        else:
            raise ValueError(f"Unknown scheduler type: {self.config.training.scheduler_type}")

        # Load scheduler state if resuming
        resume_path = Path(self.config.training.checkpoint_dir) / "latest.pt"
        if resume_path.exists() and self.scheduler is not None:
            checkpoint = torch.load(resume_path, map_location=self.device, weights_only=False)
            if checkpoint.get("scheduler_state_dict"):
                try:
                    self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
                    print(f"  Scheduler state restored")
                except (ValueError, RuntimeError) as e:
                    print(f"  Scheduler state mismatch, reinitializing: {e}")

        print(f"  Scheduler: {self.config.training.scheduler_type}, warmup: {self.config.training.warmup_steps}, total: {total_steps}")

    def _calculate_total_steps(self) -> int:
        """Calculate total training steps."""
        if self.config.training.max_steps is not None:
            return self.config.training.max_steps

        if self.config.training.stage == "stage2_dual_task":
            steps_per_epoch = (len(self.swb_train_loader) + len(self.oto_train_loader)) // self.config.training.gradient_accumulation_steps
        else:
            steps_per_epoch = len(self.train_loader) // self.config.training.gradient_accumulation_steps
        total_steps = steps_per_epoch * self.config.training.num_epochs
        return total_steps

    def _setup_logger(self):
        """Initialize WandB logging if enabled."""
        if self.config.training.wandb_project is not None:
            try:
                import wandb
                wandb.init(
                    project=self.config.training.wandb_project,
                    name=self.config.training.wandb_run_name,
                    config=self.config.to_dict(),
                    resume="allow",
                )
                self.use_wandb = True
                print(f"  WandB enabled: {self.config.training.wandb_project}/{self.config.training.wandb_run_name}")
            except ImportError:
                print("  Warning: wandb not installed, logging disabled")
                self.use_wandb = False
        else:
            print("  WandB disabled")

    def _setup_mimi_decoder(self):
        """Preload Mimi decoder if audio generation is enabled. Must be called before training."""
        self._mimi_decoder = None
        should_generate = (
            getattr(self.config.training, 'save_generated_audio', False)
            and self.config.training.stage in ("stage2_dual_task", "stage2_dual_task_ft")
        )
        if not should_generate:
            return
        try:
            from moshi.models.loaders import get_mimi, MIMI_NAME, DEFAULT_REPO
            import huggingface_hub
            print("  Loading Mimi decoder for audio generation...")
            mimi_path = huggingface_hub.hf_hub_download(DEFAULT_REPO, MIMI_NAME)
            # Load on CPU — loading Mimi on CUDA corrupts cuBLAS handles for other models.
            # Codes are moved to CPU before decoding; CPU decode is fast enough.
            mimi = get_mimi(mimi_path, device="cpu")
            mimi.eval()
            self._mimi_decoder = mimi
            print("  Mimi decoder ready (on CPU).")
        except Exception as e:
            print(f"  [WARNING] Could not load Mimi decoder, audio generation disabled: {e}")

    def train(self):
        """Main training loop."""
        max_steps = self.config.training.max_steps
        if max_steps is None:
            if self.config.training.stage == "stage2_dual_task":
                steps_per_epoch = len(self.oto_train_loader) + len(self.swb_train_loader)
            else:
                steps_per_epoch = len(self.train_loader)
            max_steps = steps_per_epoch * self.config.training.num_epochs

        # If global_step > max_steps it's a fresh run loading from a different
        # checkpoint (e.g. LoRA → full-finetune), so start the bar from 0.
        # If global_step <= max_steps it's resuming mid-run, show remaining progress.
        pbar_initial = self.global_step if self.global_step <= max_steps else 0
        self._pbar = tqdm(
            total=max_steps,
            initial=pbar_initial,
            desc=f"Epoch 1/{self.config.training.num_epochs}",
            unit="step",
            dynamic_ncols=True,
            smoothing=0.3,
        )

        tqdm.write(f"Starting training from epoch {self.current_epoch}, step {self.global_step}")

        for epoch in range(self.current_epoch, self.config.training.num_epochs):
            self.current_epoch = epoch
            self._pbar.set_description(f"Epoch {epoch+1}/{self.config.training.num_epochs}")

            self._train_epoch(epoch)

            # End-of-epoch validation
            tqdm.write(f"\nEnd-of-epoch validation...")
            if self.config.training.stage == "stage2_dual_task":
                val_metrics = self._validate_dual_task()
            else:
                val_metrics = self._validate()
            self._log_metrics(val_metrics, prefix="val")

            # End-of-epoch improvement check
            improved = self._check_improvement(val_metrics)
            if improved:
                self._save_best_checkpoint()
                self.patience_counter = 0
            else:
                self.patience_counter += 1

            self._save_checkpoint("latest.pt")
            tqdm.write(f"Patience: {self.patience_counter}/{self.config.training.early_stopping_patience}")

            if self.patience_counter >= self.config.training.early_stopping_patience:
                tqdm.write(f"\nEarly stopping at epoch {epoch+1}")
                break

        # Save final checkpoint
        self._save_checkpoint("final.pt")
        self._pbar.close()

        if self.use_wandb:
            import wandb
            wandb.finish()

        tqdm.write(f"\n{'='*70}")
        tqdm.write(f"Training complete!")
        tqdm.write(f"Best metric: {self.best_metric:.4f}")
        tqdm.write(f"{'='*70}")

    def _train_epoch(self, epoch: int):
        """Train for one epoch."""
        self.model.train()
        self.optimizer.zero_grad()

        use_amp = self.config.training.mixed_precision
        dtype = torch.bfloat16 if use_amp else torch.float32

        if self.config.training.stage == "stage2_dual_task":
            self._train_epoch_dual_task(epoch, use_amp, dtype)
            return

        # Resample stratified windows for this epoch
        if hasattr(self, 'train_dataset') and hasattr(self.train_dataset, 'resample_epoch'):
            self.train_dataset.resample_epoch()

        for step, batch in enumerate(self.train_loader):
            # Forward with autocast (bf16)
            with torch.cuda.amp.autocast(enabled=use_amp, dtype=dtype):
                if self.config.training.stage == "stage2":
                    loss, loss_dict = self._train_step_stage2(batch)
                else:
                    loss, loss_dict = self._train_step_stage3(batch)

                # Scale loss for gradient accumulation
                loss = loss / self.config.training.gradient_accumulation_steps

            # Backward (frees the classification computation graph)
            loss.backward()

            # Text regularization: separate forward+backward after main graph is freed
            weight_text = getattr(self.config.training, 'weight_text', 0.0)
            if weight_text > 0 and hasattr(self, 'text_train_loader'):
                with torch.cuda.amp.autocast(enabled=use_amp, dtype=dtype):
                    text_loss, text_ld = self._train_step_text_reg(weight_text)
                    text_loss = text_loss / self.config.training.gradient_accumulation_steps
                text_loss.backward()
                loss_dict["loss_text"] = text_ld.get("loss_text", 0.0)
                loss_dict["text_ppl"] = text_ld.get("text_ppl", 0.0)
                loss_dict["text_token_acc"] = text_ld.get("text_token_acc", 0.0)

            # Optimizer step (if accumulated enough)
            if (step + 1) % self.config.training.gradient_accumulation_steps == 0:
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.training.max_grad_norm
                )

                # Update
                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()
                self.optimizer.zero_grad()

                self.global_step += 1
                if hasattr(self, '_pbar') and self._pbar is not None:
                    self._pbar.update(1)

                # Logging
                if self.global_step % self.config.training.log_every_steps == 0:
                    self._log_training_step(loss_dict, loss.item() * self.config.training.gradient_accumulation_steps)

                # Validation + checkpointing
                if self.global_step % self.config.training.eval_every_steps == 0:
                    tqdm.write(f"\n  Validation (step {self.global_step})...")
                    val_metrics = self._validate()
                    self._log_metrics(val_metrics, prefix="val")

                    # Check improvement and save best
                    improved = self._check_improvement(val_metrics)
                    if improved:
                        self._save_best_checkpoint()
                        self.patience_counter = 0
                    else:
                        self.patience_counter += 1
                        tqdm.write(f"  Patience: {self.patience_counter}/{self.config.training.early_stopping_patience}")
                        if self.patience_counter >= self.config.training.early_stopping_patience:
                            tqdm.write(f"\n  Early stopping at step {self.global_step}")
                            return

                    # Save latest
                    self._save_checkpoint("latest.pt")
                    self.model.train()

            # Check max_steps
            if self.config.training.max_steps is not None and self.global_step >= self.config.training.max_steps:
                tqdm.write(f"\nReached max_steps={self.config.training.max_steps}")
                return

    def _train_step_stage2(self, batch):
        """Training step for Stage 2 (codebook prediction)."""
        codes_ch0 = batch["codes_ch0"].to(self.device)
        codes_ch1 = batch["codes_ch1"].to(self.device)

        outputs = self.model(
            codes_ch0=codes_ch0,
            codes_ch1=codes_ch1,
            mode="codebook",
            weight_shift=self.config.training.weight_shift,
            weight_codebook=self.config.training.weight_codebook,
        )

        return outputs["loss"], outputs["loss_dict"]

    def _train_epoch_dual_task(self, epoch: int, use_amp: bool, dtype):
        """Train epoch with alternating SWB/Oto batches."""
        if hasattr(self.swb_train_loader.sampler, 'set_epoch'):
            self.swb_train_loader.sampler.set_epoch(epoch)

        swb_iter = iter(self.swb_train_loader)
        oto_iter = iter(self.oto_train_loader)
        swb_exhausted = False
        oto_exhausted = False
        use_swb_next = False  # start with oto
        step = 0

        while not (swb_exhausted and oto_exhausted):
            batch = None
            if use_swb_next and not swb_exhausted:
                try:
                    batch = next(swb_iter)
                except StopIteration:
                    swb_exhausted = True
            if batch is None and not oto_exhausted:
                try:
                    batch = next(oto_iter)
                except StopIteration:
                    oto_exhausted = True
            if batch is None and not swb_exhausted:
                try:
                    batch = next(swb_iter)
                except StopIteration:
                    swb_exhausted = True

            if batch is None:
                break

            use_swb_next = not use_swb_next

            with torch.cuda.amp.autocast(enabled=use_amp, dtype=dtype):
                loss, loss_dict = self._train_step_dual_task(batch)
                loss = loss / self.config.training.gradient_accumulation_steps

            loss.backward()

            if (step + 1) % self.config.training.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.training.max_grad_norm,
                )
                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()
                self.optimizer.zero_grad()
                self.global_step += 1
                if hasattr(self, '_pbar') and self._pbar is not None:
                    self._pbar.update(1)

                if self.global_step % self.config.training.log_every_steps == 0:
                    self._log_training_step(loss_dict, loss.item() * self.config.training.gradient_accumulation_steps)

                if self.global_step % self.config.training.eval_every_steps == 0:
                    tqdm.write(f"\n  Validation (step {self.global_step})...")
                    val_metrics = self._validate_dual_task()
                    self._log_metrics(val_metrics, prefix="val")
                    improved = self._check_improvement(val_metrics)
                    if improved:
                        self._save_best_checkpoint()
                        self.patience_counter = 0
                    else:
                        self.patience_counter += 1
                        tqdm.write(f"  Patience: {self.patience_counter}/{self.config.training.early_stopping_patience}")
                        if self.patience_counter >= self.config.training.early_stopping_patience:
                            tqdm.write(f"\n  Early stopping at step {self.global_step}")
                            return
                    self._save_checkpoint("latest.pt")
                    self.model.train()

            step += 1
            if self.config.training.max_steps is not None and self.global_step >= self.config.training.max_steps:
                tqdm.write(f"\nReached max_steps={self.config.training.max_steps}")
                return

    def _get_codebook_weights(self):
        """Get per-codebook weight tensor from config, or None for equal weighting."""
        cb_weights = getattr(self.config.training, 'codebook_weights', None)
        if cb_weights is not None:
            return torch.tensor(cb_weights, dtype=torch.float32, device=self.device)
        return None

    def _train_step_dual_task(self, batch):
        """Training step for dual-task Stage 2."""
        codes_ch0 = batch["codes_ch0"].to(self.device)
        codes_ch1 = batch["codes_ch1"].to(self.device)
        mimi_feat_ch0 = batch["mimi_feat_ch0"].to(self.device)
        mimi_feat_ch1 = batch["mimi_feat_ch1"].to(self.device)

        has_text = batch.get("has_text", False)
        text_kwargs = {}
        if has_text and "text_input_ids" in batch:
            text_kwargs["text_input_ids"] = batch["text_input_ids"].to(self.device)
            text_kwargs["text_labels"] = batch["text_labels"].to(self.device)
            text_kwargs["text_attention_mask"] = batch["text_attention_mask"].to(self.device)

        weight_text = getattr(self.config.training, 'weight_text', 1.0)
        text_kwargs["weight_text"] = weight_text if has_text else 0.0

        outputs = self.model(
            codes_ch0=codes_ch0,
            codes_ch1=codes_ch1,
            mode="dual_task",
            weight_codebook=self.config.training.weight_codebook,
            mimi_feat_ch0=mimi_feat_ch0,
            mimi_feat_ch1=mimi_feat_ch1,
            codebook_weights=self._get_codebook_weights(),
            **text_kwargs,
        )
        return outputs["loss"], outputs["loss_dict"]

    @torch.no_grad()
    def _validate_dual_task(self):
        """Validation for dual-task Stage 2: audio ppl on both datasets + text metrics on SWB."""
        self.model.eval()
        weight_text = getattr(self.config.training, 'weight_text', 1.0)
        cb_weights = self._get_codebook_weights()

        if not hasattr(self, '_text_tokenizer'):
            from transformers import AutoTokenizer
            self._text_tokenizer = AutoTokenizer.from_pretrained(
                self.config.model.qwen_model_name, trust_remote_code=True
            )

        swb_audio_losses = []
        swb_text_losses = []
        swb_text_accs = []
        oto_audio_losses = []
        cb_loss_accum = {}
        cb_batch_count = 0
        all_ref_texts = []
        all_hyp_texts = []
        max_val_batches = getattr(self.config.training, 'max_val_batches', None)

        for val_i, batch in enumerate(self.swb_val_loader):
            if max_val_batches and val_i >= max_val_batches:
                break
            codes_ch0 = batch["codes_ch0"].to(self.device)
            codes_ch1 = batch["codes_ch1"].to(self.device)
            mimi_feat_ch0 = batch["mimi_feat_ch0"].to(self.device)
            mimi_feat_ch1 = batch["mimi_feat_ch1"].to(self.device)

            text_kwargs = {}
            if "text_input_ids" in batch:
                text_kwargs["text_input_ids"] = batch["text_input_ids"].to(self.device)
                text_kwargs["text_labels"] = batch["text_labels"].to(self.device)
                text_kwargs["text_attention_mask"] = batch["text_attention_mask"].to(self.device)
                text_kwargs["weight_text"] = weight_text

            cb_weights = self._get_codebook_weights()
            outputs = self.model(
                codes_ch0=codes_ch0, codes_ch1=codes_ch1,
                mode="dual_task", weight_codebook=1.0,
                mimi_feat_ch0=mimi_feat_ch0, mimi_feat_ch1=mimi_feat_ch1,
                codebook_weights=cb_weights,
                return_text_preds=True,
                **text_kwargs,
            )
            ld = outputs["loss_dict"]
            swb_audio_losses.append(ld["loss_audio"])
            if "loss_text" in ld:
                swb_text_losses.append(ld["loss_text"])
                swb_text_accs.append(ld["text_token_acc"])

            if "text_preds" in outputs and "text_labels_shifted" in outputs:
                preds = outputs["text_preds"].cpu()
                labels = outputs["text_labels_shifted"].cpu()
                for i in range(preds.size(0)):
                    valid = labels[i] != -100
                    if valid.any():
                        ref_ids = labels[i][valid].tolist()
                        hyp_ids = preds[i][valid].tolist()
                        ref_text = self._text_tokenizer.decode(ref_ids, skip_special_tokens=False)
                        hyp_text = self._text_tokenizer.decode(hyp_ids, skip_special_tokens=False)
                        all_ref_texts.append(ref_text)
                        all_hyp_texts.append(hyp_text)

            cb_targets_ch0 = codes_ch0[:, 1:, :]
            cb_targets_ch1 = codes_ch1[:, 1:, :]
            batch_cb = per_codebook_losses(
                outputs["logits_ch0"], outputs["logits_ch1"],
                cb_targets_ch0, cb_targets_ch1,
            )
            for k, v in batch_cb.items():
                if "_avg" in k:
                    cb_loss_accum[k] = cb_loss_accum.get(k, 0.0) + v
            cb_batch_count += 1

        for val_i, batch in enumerate(self.oto_val_loader):
            if max_val_batches and val_i >= max_val_batches:
                break
            codes_ch0 = batch["codes_ch0"].to(self.device)
            codes_ch1 = batch["codes_ch1"].to(self.device)
            mimi_feat_ch0 = batch["mimi_feat_ch0"].to(self.device)
            mimi_feat_ch1 = batch["mimi_feat_ch1"].to(self.device)

            outputs = self.model(
                codes_ch0=codes_ch0, codes_ch1=codes_ch1,
                mode="dual_task", weight_codebook=1.0,
                mimi_feat_ch0=mimi_feat_ch0, mimi_feat_ch1=mimi_feat_ch1,
                codebook_weights=cb_weights,
                weight_text=0.0,
            )
            oto_audio_losses.append(outputs["loss_dict"]["loss_audio"])

            cb_targets_ch0 = codes_ch0[:, 1:, :]
            cb_targets_ch1 = codes_ch1[:, 1:, :]
            batch_cb = per_codebook_losses(
                outputs["logits_ch0"], outputs["logits_ch1"],
                cb_targets_ch0, cb_targets_ch1,
            )
            for k, v in batch_cb.items():
                if "_avg" in k:
                    cb_loss_accum[k] = cb_loss_accum.get(k, 0.0) + v
            cb_batch_count += 1

        metrics = {}
        if swb_audio_losses:
            avg_swb_audio = np.mean(swb_audio_losses)
            metrics["audio_ppl_swb"] = float(np.exp(avg_swb_audio / 2))
            metrics["audio_loss_swb"] = float(avg_swb_audio)
        if oto_audio_losses:
            avg_oto_audio = np.mean(oto_audio_losses)
            metrics["audio_ppl_oto"] = float(np.exp(avg_oto_audio / 2))
            metrics["audio_loss_oto"] = float(avg_oto_audio)
        if swb_text_losses:
            avg_text_loss = np.mean(swb_text_losses)
            metrics["text_ppl"] = float(np.exp(avg_text_loss))
            metrics["text_loss"] = float(avg_text_loss)
            metrics["text_token_acc"] = float(np.mean(swb_text_accs))
        if all_ref_texts:
            metrics["text_wer"] = float(self._compute_wer(all_ref_texts, all_hyp_texts))

        all_audio = swb_audio_losses + oto_audio_losses
        if all_audio:
            avg_audio = np.mean(all_audio)
            metrics["audio_ppl"] = float(np.exp(avg_audio / 2))

        if cb_batch_count > 0:
            for k, v in cb_loss_accum.items():
                avg_loss = v / cb_batch_count
                ppl_key = f"codebooks/{k}_ppl"
                metrics[ppl_key] = float(np.exp(avg_loss))

        # Combined metric for reference/logging only (NOT used for model selection)
        combined = metrics.get("audio_ppl", 999)
        if "text_ppl" in metrics and weight_text > 0:
            combined = combined + metrics["text_ppl"]
        metrics["combined_metric"] = combined
        # Model selection uses audio_ppl only (see _check_improvement)

        # Decode predicted codebook tokens with Mimi and log to wandb
        if self.use_wandb or getattr(self.config.training, 'save_generated_audio', False):
            self._generate_and_log_audio()

        return metrics

    @staticmethod
    def _compute_wer(refs, hyps):
        """Word Error Rate via Levenshtein edit distance."""
        total_ref_words = 0
        total_errors = 0
        for ref, hyp in zip(refs, hyps):
            ref_words = ref.split()
            hyp_words = hyp.split()
            total_ref_words += len(ref_words)
            n, m = len(ref_words), len(hyp_words)
            dp = list(range(m + 1))
            for i in range(1, n + 1):
                prev = dp[0]
                dp[0] = i
                for j in range(1, m + 1):
                    temp = dp[j]
                    if ref_words[i - 1] == hyp_words[j - 1]:
                        dp[j] = prev
                    else:
                        dp[j] = 1 + min(prev, dp[j], dp[j - 1])
                    prev = temp
            total_errors += dp[m]
        return total_errors / max(total_ref_words, 1)

    @torch.no_grad()
    def _generate_and_log_audio(self, num_samples: int = 2, **kwargs):
        """
        Decode predicted codebook tokens from a val forward pass with Mimi.

        No autoregressive loop. Runs the same teacher-forced forward pass that
        training uses, takes argmax of logits to get predicted codebook indices,
        and decodes both predicted and ground truth with Mimi for comparison.

        Saves stereo WAVs (ch0=left/user, ch1=right/agent) and logs to wandb.
        """
        if self._mimi_decoder is None:
            return

        try:
            self._generate_and_log_audio_inner(num_samples)
        except Exception as e:
            print(f"  [gen] Audio generation failed (non-fatal): {e}")

    def _generate_and_log_audio_inner(self, num_samples: int = 2):
        import torchaudio

        mimi = self._mimi_decoder  # on CPU
        MIMI_SR = 24_000
        save_dir = Path(self.config.training.checkpoint_dir) / "generated_audio"
        save_dir.mkdir(parents=True, exist_ok=True)

        wandb_audios = {}
        sample_count = 0

        def decode_codes(codes):
            """[1, T, 8] codebook indices -> [T_samples] audio on CPU."""
            c = codes.cpu().long().permute(0, 2, 1)  # [1, 8, T]
            audio = mimi.decode(c)
            if audio.dim() == 3:
                audio = audio.squeeze(1)
            return audio.squeeze(0)  # [T_samples]

        for batch in self.oto_val_loader:
            if sample_count >= num_samples:
                break

            mf0 = batch.get("mimi_feat_ch0")
            mf1 = batch.get("mimi_feat_ch1")
            codes0 = batch["codes_ch0"]
            codes1 = batch["codes_ch1"]

            if mf0 is None:
                break

            # Skip batches that are mostly silence
            vad0 = batch.get("vad_ch0", torch.zeros(1))
            vad1 = batch.get("vad_ch1", torch.zeros(1))
            speech_ratio = ((vad0 > 0.5).float().mean() + (vad1 > 0.5).float().mean()) / 2
            if speech_ratio < 0.2:
                continue

            mf0 = mf0.to(self.device)
            mf1 = mf1.to(self.device)
            codes0 = codes0.to(self.device)
            codes1 = codes1.to(self.device)

            # Same forward pass as training — codebook prediction with teacher forcing
            outputs = self.model(
                codes_ch0=codes0, codes_ch1=codes1,
                mode="codebook",
                mimi_feat_ch0=mf0, mimi_feat_ch1=mf1,
            )

            # Argmax of logits -> predicted codes [B, T-1, 8]
            pred_codes0 = outputs["logits_ch0"].argmax(dim=-1)
            pred_codes1 = outputs["logits_ch1"].argmax(dim=-1)
            B = pred_codes0.shape[0]

            for b in range(min(B, num_samples - sample_count)):
                step_tag = f"step{self.global_step:06d}"

                # Decode ground truth
                gt_audio0 = decode_codes(codes0[b:b+1])
                gt_audio1 = decode_codes(codes1[b:b+1])
                min_len = min(gt_audio0.shape[0], gt_audio1.shape[0])
                gt_stereo = torch.stack([gt_audio0[:min_len], gt_audio1[:min_len]])
                gt_path = save_dir / f"{step_tag}_sample{sample_count}_gt.wav"
                torchaudio.save(str(gt_path), gt_stereo, MIMI_SR)

                # Decode predicted
                pred_audio0 = decode_codes(pred_codes0[b:b+1])
                pred_audio1 = decode_codes(pred_codes1[b:b+1])
                min_len = min(pred_audio0.shape[0], pred_audio1.shape[0])
                pred_stereo = torch.stack([pred_audio0[:min_len], pred_audio1[:min_len]])
                pred_path = save_dir / f"{step_tag}_sample{sample_count}_pred.wav"
                torchaudio.save(str(pred_path), pred_stereo, MIMI_SR)

                print(f"  [gen] Saved: {gt_path.name} + {pred_path.name}")

                if self.use_wandb:
                    import wandb
                    wandb_audios[f"gen/sample{sample_count}_gt"] = wandb.Audio(
                        gt_stereo.T.numpy(), sample_rate=MIMI_SR,
                        caption="Ground truth (left=ch0/user, right=ch1/agent)",
                    )
                    wandb_audios[f"gen/sample{sample_count}_pred"] = wandb.Audio(
                        pred_stereo.T.numpy(), sample_rate=MIMI_SR,
                        caption="Predicted (left=ch0/user, right=ch1/agent)",
                    )

                sample_count += 1
                if sample_count >= num_samples:
                    break

        if wandb_audios and self.use_wandb:
            import wandb
            wandb.log(wandb_audios, step=self.global_step)

    def _get_mimi_features(self, batch):
        """Extract continuous Mimi features from batch if available."""
        if "mimi_feat_ch0" in batch:
            return (
                batch["mimi_feat_ch0"].to(self.device),
                batch["mimi_feat_ch1"].to(self.device),
            )
        return None, None

    def _build_stage3_targets(self, batch):
        """Extract all Stage 3 targets from a batch, respecting config weights."""
        tc = self.config.training
        targets = {}

        vad_ch0 = batch["vad_ch0"].to(self.device)
        vad_ch1 = batch["vad_ch1"].to(self.device)

        # Context-aware sparse labels
        weight_eot = getattr(tc, 'weight_eot', 0.0)
        if weight_eot > 0 and "eot_ch0" in batch:
            targets["eot_targets"] = torch.stack([
                batch["eot_ch0"].to(self.device),
                batch["eot_ch1"].to(self.device),
            ], dim=2)

        weight_hold = getattr(tc, 'weight_hold', 0.0)
        if weight_hold > 0 and "hold_ch0" in batch:
            targets["hold_targets"] = torch.stack([
                batch["hold_ch0"].to(self.device),
                batch["hold_ch1"].to(self.device),
            ], dim=2)

        weight_bot = getattr(tc, 'weight_bot', 0.0)
        if weight_bot > 0 and "bot_ch0" in batch:
            targets["bot_targets"] = torch.stack([
                batch["bot_ch0"].to(self.device),
                batch["bot_ch1"].to(self.device),
            ], dim=2)

        weight_bc = getattr(tc, 'weight_bc', 0.0)
        if weight_bc > 0 and "bc_ch0" in batch:
            targets["bc_targets"] = torch.stack([
                batch["bc_ch0"].to(self.device),
                batch["bc_ch1"].to(self.device),
            ], dim=2)

        weight_vad = getattr(tc, 'weight_vad', 0.0)
        if weight_vad > 0:
            targets["vad_targets"] = torch.stack([vad_ch0, vad_ch1], dim=2)

        weight_fvad = getattr(tc, 'weight_fvad', 0.0)
        if weight_fvad > 0:
            from dualturn.model.losses import compute_fvad_targets
            fvad_bins = getattr(tc, 'fvad_bins', [3, 6, 12, 25])
            fvad_targets, fvad_mask = compute_fvad_targets(vad_ch0, vad_ch1, fvad_bins)
            targets["fvad_targets"] = fvad_targets
            targets["fvad_mask"] = fvad_mask

        return targets

    def _train_step_stage3(self, batch):
        """Training step for Stage 3 (EOT/HOLD/BOT/BC/VAD/FVAD + auxiliary codebook)."""
        tc = self.config.training
        codes_ch0 = batch["codes_ch0"].to(self.device)
        codes_ch1 = batch["codes_ch1"].to(self.device)

        targets = self._build_stage3_targets(batch)
        mimi_feat_ch0, mimi_feat_ch1 = self._get_mimi_features(batch)

        outputs = self.model(
            codes_ch0=codes_ch0,
            codes_ch1=codes_ch1,
            mode="shift",
            weight_eot=getattr(tc, 'weight_eot', 0.0),
            weight_hold=getattr(tc, 'weight_hold', 0.0),
            weight_bot=getattr(tc, 'weight_bot', 0.0),
            weight_bc=getattr(tc, 'weight_bc', 0.0),
            weight_vad=getattr(tc, 'weight_vad', 0.0),
            weight_fvad=getattr(tc, 'weight_fvad', 0.0),
            weight_codebook=tc.weight_codebook,
            sparse_loss_type=getattr(tc, 'sparse_loss_type', 'focal'),
            sparse_pos_weight=getattr(tc, 'sparse_pos_weight', 20.0),
            bc_pos_weight=getattr(tc, 'bc_pos_weight', 5.0),
            eot_pos_weight=getattr(tc, 'eot_pos_weight', None),
            hold_pos_weight=getattr(tc, 'hold_pos_weight', None),
            bot_pos_weight=getattr(tc, 'bot_pos_weight', None),
            eot_alpha=getattr(tc, 'eot_alpha', 0.75),
            hold_alpha=getattr(tc, 'hold_alpha', 0.60),
            bot_alpha=getattr(tc, 'bot_alpha', 0.80),
            bc_alpha=getattr(tc, 'bc_alpha', 0.80),
            focal_gamma_sparse=getattr(tc, 'focal_gamma_sparse', 2.0),
            mimi_feat_ch0=mimi_feat_ch0,
            mimi_feat_ch1=mimi_feat_ch1,
            **targets,
        )

        return outputs["loss"], outputs["loss_dict"]

    def _train_step_text_reg(self, weight_text):
        """Text regularization step: forward SWB batch through dual_task mode for LM loss."""
        batch = self._next_text_batch()
        codes_ch0 = batch["codes_ch0"].to(self.device)
        codes_ch1 = batch["codes_ch1"].to(self.device)
        mimi_feat_ch0 = batch["mimi_feat_ch0"].to(self.device)
        mimi_feat_ch1 = batch["mimi_feat_ch1"].to(self.device)

        text_kwargs = {}
        has_text = batch.get("has_text", False)
        if has_text and "text_input_ids" in batch:
            text_kwargs["text_input_ids"] = batch["text_input_ids"].to(self.device)
            text_kwargs["text_labels"] = batch["text_labels"].to(self.device)
            text_kwargs["text_attention_mask"] = batch["text_attention_mask"].to(self.device)
        text_kwargs["weight_text"] = weight_text if has_text else 0.0

        outputs = self.model(
            codes_ch0=codes_ch0, codes_ch1=codes_ch1,
            mode="dual_task",
            weight_codebook=0.0,
            mimi_feat_ch0=mimi_feat_ch0, mimi_feat_ch1=mimi_feat_ch1,
            codebook_weights=self._get_codebook_weights(),
            **text_kwargs,
        )
        return outputs["loss"], outputs["loss_dict"]

    @torch.no_grad()
    def _validate(self):
        """Run validation: EOT/HOLD/BOT/BC F1, VAD acc, FVAD AUC, codebook ppl, losses."""
        self.model.eval()
        tc = self.config.training
        is_stage3 = tc.stage in ("stage3", "linear_probe", "full_finetune", "lstm_baseline")
        weight_fvad = getattr(tc, 'weight_fvad', 0.0)
        fvad_bins = getattr(tc, 'fvad_bins', [3, 6, 12, 25])

        all_loss_dicts = []
        # Per-task prediction/target accumulators
        task_preds = {t: [] for t in ["eot", "hold", "bot", "bc", "vad"]}
        task_targets = {t: [] for t in ["eot", "hold", "bot", "bc", "vad"]}
        all_fvad_preds = []
        all_fvad_targets = []
        all_fvad_masks = []
        cb_loss_accum = {}
        cb_batch_count = 0
        boundary_ce_sum = 0.0
        boundary_frame_count = 0
        nonboundary_ce_sum = 0.0
        nonboundary_frame_count = 0

        max_val_batches = getattr(self.config.training, 'max_val_batches', None)
        for val_i, batch in enumerate(self.val_loader):
            if max_val_batches and val_i >= max_val_batches:
                break
            codes_ch0 = batch["codes_ch0"].to(self.device)
            codes_ch1 = batch["codes_ch1"].to(self.device)

            if tc.stage == "stage2":
                outputs = self.model(
                    codes_ch0=codes_ch0,
                    codes_ch1=codes_ch1,
                    mode="codebook",
                    weight_codebook=tc.weight_codebook,
                )
                all_loss_dicts.append(outputs["loss_dict"])

                cb_targets_ch0 = codes_ch0[:, 1:, :]
                cb_targets_ch1 = codes_ch1[:, 1:, :]
                batch_cb_losses = per_codebook_losses(
                    outputs["logits_ch0"], outputs["logits_ch1"],
                    cb_targets_ch0, cb_targets_ch1
                )
                for k, v in batch_cb_losses.items():
                    if "_avg" in k:
                        cb_loss_accum[k] = cb_loss_accum.get(k, 0.0) + v
                cb_batch_count += 1
                continue

            # --- Stage 3 ---
            mimi_feat_ch0, mimi_feat_ch1 = self._get_mimi_features(batch)
            if self.model.input_mode == "continuous" and mimi_feat_ch0 is not None:
                embeddings = self.model.mimi_projection(mimi_feat_ch0, mimi_feat_ch1)
            else:
                embeddings = self.model.audio_embeddings(codes_ch0, codes_ch1)

            use_all_layers = self.model.per_task_layer_attention or self.model.probe_layer is not None
            backbone_out = self.model.backbone(embeddings, output_all_hidden_states=use_all_layers)

            all_hidden_stack = None
            if use_all_layers:
                all_hidden_stack = torch.stack(list(backbone_out), dim=0)

            if self.model.probe_layer == "weighted":
                weights = torch.softmax(self.model.layer_weights, dim=0)
                hidden_states = (all_hidden_stack * weights[:, None, None, None]).sum(dim=0)
            elif isinstance(self.model.probe_layer, int):
                hidden_states = backbone_out[self.model.probe_layer]
            elif use_all_layers:
                hidden_states = backbone_out[-1]
            else:
                hidden_states = backbone_out

            B, T, _ = hidden_states.shape

            head_map = {
                "eot": (self.model.eot_head_ch0, self.model.eot_head_ch1),
                "hold": (self.model.hold_head_ch0, self.model.hold_head_ch1),
                "bot": (self.model.bot_head_ch0, self.model.bot_head_ch1),
                "bc": (self.model.bc_head_ch0, self.model.bc_head_ch1),
                "vad": (self.model.vad_head_ch0, self.model.vad_head_ch1),
            }
            logits_map = {}
            for task_name, (head0, head1) in head_map.items():
                if self.model.per_task_layer_attention and all_hidden_stack is not None:
                    task_h = self.model._get_task_hidden(task_name, all_hidden_stack)
                else:
                    task_h = hidden_states
                l0 = head0(task_h).squeeze(-1)
                l1 = head1(task_h).squeeze(-1)
                logits = torch.stack([l0, l1], dim=-1)
                logits_map[task_name] = logits

                weight_key = f"weight_{task_name}"
                if getattr(tc, weight_key, 0.0) > 0:
                    task_preds[task_name].append(torch.sigmoid(logits).cpu())
                    # Get targets from batch
                    t_ch0_key = f"{task_name}_ch0"
                    t_ch1_key = f"{task_name}_ch1"
                    if t_ch0_key in batch:
                        tgt = torch.stack([batch[t_ch0_key], batch[t_ch1_key]], dim=2)
                        task_targets[task_name].append(tgt)

            # FVAD
            fvad_logits_val = None
            fvad_targets_val = None
            fvad_mask_val = None
            vad_ch0_b = batch["vad_ch0"].to(self.device)
            vad_ch1_b = batch["vad_ch1"].to(self.device)
            if weight_fvad > 0:
                from dualturn.model.losses import compute_fvad_targets
                fvad_h = self.model._get_task_hidden("fvad", all_hidden_stack) if (self.model.per_task_layer_attention and all_hidden_stack is not None) else hidden_states
                fvad_logits_val = self.model.fvad_head(fvad_h)
                fvad_probs_val = torch.sigmoid(fvad_logits_val)
                fvad_targets_val, fvad_mask_val = compute_fvad_targets(
                    vad_ch0_b, vad_ch1_b, fvad_bins
                )
                all_fvad_preds.append(fvad_probs_val.cpu())
                all_fvad_targets.append(fvad_targets_val.cpu())
                all_fvad_masks.append(fvad_mask_val.cpu())

            # Codebook (auxiliary)
            h_for_depth = self.model.audio_adapter(hidden_states) if self.model.audio_adapter is not None else hidden_states
            cb_logits_ch0, cb_logits_ch1 = self.model.depth_predictor(
                h_for_depth, codes_ch0, codes_ch1
            )
            cb_targets_ch0 = codes_ch0[:, 1:, :]
            cb_targets_ch1 = codes_ch1[:, 1:, :]

            batch_cb_losses = per_codebook_losses(
                cb_logits_ch0, cb_logits_ch1, cb_targets_ch0, cb_targets_ch1
            )
            for k, v in batch_cb_losses.items():
                if "_avg" in k:
                    cb_loss_accum[k] = cb_loss_accum.get(k, 0.0) + v
            cb_batch_count += 1

            # Build targets for loss computation
            targets_kwargs = self._build_stage3_targets(batch)
            from dualturn.model.losses import combined_loss
            _, loss_dict = combined_loss(
                eot_logits=logits_map["eot"] if getattr(tc, 'weight_eot', 0.0) > 0 else None,
                eot_targets=targets_kwargs.get("eot_targets"),
                hold_logits=logits_map["hold"] if getattr(tc, 'weight_hold', 0.0) > 0 else None,
                hold_targets=targets_kwargs.get("hold_targets"),
                bot_logits=logits_map["bot"] if getattr(tc, 'weight_bot', 0.0) > 0 else None,
                bot_targets=targets_kwargs.get("bot_targets"),
                bc_logits=logits_map["bc"] if getattr(tc, 'weight_bc', 0.0) > 0 else None,
                bc_targets=targets_kwargs.get("bc_targets"),
                vad_logits_ch0=logits_map["vad"][:, :, 0] if getattr(tc, 'weight_vad', 0.0) > 0 else None,
                vad_logits_ch1=logits_map["vad"][:, :, 1] if getattr(tc, 'weight_vad', 0.0) > 0 else None,
                vad_targets_ch0=targets_kwargs.get("vad_targets", torch.zeros(1))[:, :, 0] if "vad_targets" in targets_kwargs else None,
                vad_targets_ch1=targets_kwargs.get("vad_targets", torch.zeros(1))[:, :, 1] if "vad_targets" in targets_kwargs else None,
                fvad_logits=fvad_logits_val if weight_fvad > 0 else None,
                fvad_targets=fvad_targets_val,
                fvad_mask=fvad_mask_val,
                codebook_logits_ch0=cb_logits_ch0,
                codebook_logits_ch1=cb_logits_ch1,
                codebook_targets_ch0=cb_targets_ch0,
                codebook_targets_ch1=cb_targets_ch1,
                weight_eot=getattr(tc, 'weight_eot', 0.0),
                weight_hold=getattr(tc, 'weight_hold', 0.0),
                weight_bot=getattr(tc, 'weight_bot', 0.0),
                weight_bc=getattr(tc, 'weight_bc', 0.0),
                weight_vad=getattr(tc, 'weight_vad', 0.0),
                weight_fvad=weight_fvad,
                weight_codebook=tc.weight_codebook,
                sparse_loss_type=getattr(tc, 'sparse_loss_type', 'focal'),
                sparse_pos_weight=getattr(tc, 'sparse_pos_weight', 20.0),
                bc_pos_weight=getattr(tc, 'bc_pos_weight', 5.0),
                eot_pos_weight=getattr(tc, 'eot_pos_weight', None),
                hold_pos_weight=getattr(tc, 'hold_pos_weight', None),
                bot_pos_weight=getattr(tc, 'bot_pos_weight', None),
                eot_alpha=getattr(tc, 'eot_alpha', 0.75),
                hold_alpha=getattr(tc, 'hold_alpha', 0.60),
                bot_alpha=getattr(tc, 'bot_alpha', 0.80),
                bc_alpha=getattr(tc, 'bc_alpha', 0.80),
                focal_gamma_sparse=getattr(tc, 'focal_gamma_sparse', 2.0),
            )
            all_loss_dicts.append(loss_dict)

        # --- Aggregate ---
        metrics = {}
        metrics["loss"] = np.mean([d["loss_total"] for d in all_loss_dicts])

        # Per-task losses
        for loss_key in ["loss_eot", "loss_hold", "loss_bot", "loss_bc", "loss_vad", "loss_fvad", "loss_codebook"]:
            if loss_key in all_loss_dicts[0]:
                metrics[loss_key] = np.mean([d[loss_key] for d in all_loss_dicts])

        if "loss_codebook" in metrics:
            metrics["perplexity"] = compute_perplexity(metrics["loss_codebook"] / 2.0)

        # Event AUC-ROC (primary) + F1 (secondary) for EOT, HOLD, BOT, BC
        for task_name in ["eot", "hold", "bot", "bc"]:
            if len(task_preds[task_name]) > 0 and len(task_targets[task_name]) > 0:
                preds_cat = torch.cat(task_preds[task_name], dim=0)
                targets_cat = torch.cat(task_targets[task_name], dim=0)

                auc_metrics = compute_event_auc(preds_cat, targets_cat)
                metrics[f"{task_name}_auc"] = auc_metrics["avg_auc"]

                f1_metrics = compute_shift_f1(preds_cat, targets_cat)
                metrics[f"{task_name}_f1"] = f1_metrics["avg_f1"]
                metrics[f"{task_name}_precision"] = f1_metrics["avg_precision"]
                metrics[f"{task_name}_recall"] = f1_metrics["avg_recall"]

        # VAD accuracy
        if len(task_preds["vad"]) > 0 and len(task_targets["vad"]) > 0:
            vad_p = torch.cat(task_preds["vad"], dim=0).numpy()
            vad_t = torch.cat(task_targets["vad"], dim=0).numpy()
            binary_vad_p = (vad_p > 0.5).astype(float)
            binary_vad_t = (vad_t > 0.5).astype(float)
            metrics["vad_acc"] = float((binary_vad_p == binary_vad_t).mean())

        # FVAD metrics
        if len(all_fvad_preds) > 0:
            fvad_p = torch.cat(all_fvad_preds, dim=0)
            fvad_t = torch.cat(all_fvad_targets, dim=0)
            fvad_m = torch.cat(all_fvad_masks, dim=0)
            mask_exp = fvad_m.unsqueeze(-1).expand_as(fvad_p)
            valid_p = fvad_p[mask_exp].numpy()
            valid_t = fvad_t[mask_exp].numpy()
            binary_t = (valid_t > 0.5).astype(float)
            try:
                from sklearn.metrics import roc_auc_score
                metrics["fvad_auc"] = float(roc_auc_score(binary_t, valid_p))
            except (ValueError, ImportError):
                metrics["fvad_auc"] = 0.5
            binary_p = (valid_p > 0.5).astype(float)
            metrics["fvad_acc"] = float((binary_p == binary_t).mean())

        # Per-codebook perplexity
        if cb_batch_count > 0:
            for k in cb_loss_accum:
                avg_loss = cb_loss_accum[k] / cb_batch_count
                metrics[f"codebooks/{k}_loss"] = avg_loss
                metrics[f"codebooks/{k}_ppl"] = compute_perplexity(avg_loss)

        return metrics

    def _log_training_step(self, loss_dict, total_loss):
        """Update progress bar and log to WandB."""
        lr = self.optimizer.param_groups[0]["lr"]

        task_keys = [
            ("loss_eot", "eot"), ("loss_hold", "hold"), ("loss_bot", "bot"),
            ("loss_bc", "bc"), ("loss_vad", "vad"), ("loss_fvad", "fvad"),
            ("loss_codebook", "cb"),
        ]

        postfix = {"loss": f"{total_loss:.4f}"}

        for key, short in task_keys:
            if key in loss_dict:
                fmt = ".2f" if key == "loss_codebook" else ".4f"
                postfix[short] = f"{loss_dict[key]:{fmt}}"

        if "loss_codebook" in loss_dict:
            ppl = compute_perplexity(loss_dict["loss_codebook"] / 2.0)
            postfix["ppl"] = f"{ppl:.1f}"

        if "loss_audio" in loss_dict:
            postfix["audio"] = f"{loss_dict['loss_audio']:.2f}"
            postfix["a_ppl"] = f"{loss_dict.get('audio_ppl', 0):.1f}"
        if "loss_text" in loss_dict:
            postfix["text"] = f"{loss_dict['loss_text']:.2f}"
            postfix["t_ppl"] = f"{loss_dict.get('text_ppl', 0):.1f}"

        postfix["lr"] = f"{lr:.2e}"

        if hasattr(self, '_pbar') and self._pbar is not None:
            self._pbar.set_postfix(postfix, refresh=True)
        else:
            parts = [f"[Step {self.global_step}]"] + [f"{k}={v}" for k, v in postfix.items()]
            print(" | ".join(parts))

        if self.use_wandb:
            import wandb
            wandb_dict = {
                "train/loss": total_loss,
                "train/lr": lr,
                "train/epoch": self.current_epoch,
            }
            for key, _ in task_keys:
                if key in loss_dict:
                    wandb_dict[f"train/{key}"] = loss_dict[key]
            if "loss_audio" in loss_dict:
                wandb_dict["train/loss_audio"] = loss_dict["loss_audio"]
                wandb_dict["train/audio_ppl"] = loss_dict.get("audio_ppl", 0)
            if "loss_text" in loss_dict:
                wandb_dict["train/loss_text"] = loss_dict["loss_text"]
                wandb_dict["train/text_ppl"] = loss_dict.get("text_ppl", 0)
                wandb_dict["train/text_token_acc"] = loss_dict.get("text_token_acc", 0)
            if "loss_codebook" in loss_dict:
                wandb_dict["train/perplexity"] = compute_perplexity(loss_dict["loss_codebook"] / 2.0)
            wandb.log(wandb_dict, step=self.global_step)

    def _log_metrics(self, metrics, prefix="val"):
        """Log validation metrics to console and WandB."""
        if "audio_ppl" in metrics and "loss" not in metrics:
            parts = [f"a_ppl={metrics['audio_ppl']:.1f}"]
            if "audio_ppl_swb" in metrics:
                parts.append(f"a_ppl_swb={metrics['audio_ppl_swb']:.1f}")
            if "audio_ppl_oto" in metrics:
                parts.append(f"a_ppl_oto={metrics['audio_ppl_oto']:.1f}")
            if "text_ppl" in metrics:
                parts.append(f"t_ppl={metrics['text_ppl']:.1f}")
            if "text_token_acc" in metrics:
                parts.append(f"t_acc={metrics['text_token_acc']:.3f}")
            if "text_wer" in metrics:
                parts.append(f"wer={metrics['text_wer']:.3f}")
            print(f"  {prefix} | {' | '.join(parts)}")
        else:
            print(f"  {prefix} | loss={metrics.get('loss', 0):.4f}", end="")
            task_keys = [
                ("loss_eot", "eot"), ("loss_hold", "hold"), ("loss_bot", "bot"),
                ("loss_bc", "bc"), ("loss_vad", "vad"), ("loss_fvad", "fvad"),
                ("loss_codebook", "cb"),
            ]
            loss_parts = []
            for key, short in task_keys:
                if key in metrics:
                    fmt = ".2f" if key == "loss_codebook" else ".4f"
                    loss_parts.append(f"{short}={metrics[key]:{fmt}}")
            if loss_parts:
                print(f" | {' '.join(loss_parts)}", end="")
            if "perplexity" in metrics:
                print(f" | ppl={metrics['perplexity']:.1f}", end="")
            print()

        # AUC (primary) + F1/precision/recall for event tasks
        for task_name in ["eot", "hold", "bot", "bc"]:
            parts = []
            if f"{task_name}_auc" in metrics:
                parts.append(f"auc={metrics[f'{task_name}_auc']:.4f}")
            if f"{task_name}_f1" in metrics:
                parts.append(f"f1={metrics[f'{task_name}_f1']:.4f}")
            if f"{task_name}_precision" in metrics:
                parts.append(f"P={metrics[f'{task_name}_precision']:.4f}")
            if f"{task_name}_recall" in metrics:
                parts.append(f"R={metrics[f'{task_name}_recall']:.4f}")
            if parts:
                print(f"  {prefix} | {task_name}: {' '.join(parts)}")
        if "vad_acc" in metrics:
            print(f"  {prefix} | vad_acc={metrics['vad_acc']:.4f}")
        if "fvad_auc" in metrics:
            print(f"  {prefix} | fvad_auc={metrics['fvad_auc']:.4f} fvad_acc={metrics.get('fvad_acc', 0):.4f}")

        cb_ppls = {k: v for k, v in metrics.items() if k.startswith("codebooks/") and k.endswith("_ppl") and "avg" in k}
        if cb_ppls:
            ppl_parts = [f"cb{i}={metrics.get(f'codebooks/cb{i}_avg_ppl', 0):.0f}" for i in range(8)]
            print(f"  {prefix} | per-cb ppl: {' '.join(ppl_parts)}")

        if hasattr(self.model, 'layer_weights'):
            weights = torch.softmax(self.model.layer_weights, dim=0).detach().cpu().numpy()
            top5_idx = weights.argsort()[::-1][:5]
            top5_str = ", ".join([f"L{i}={weights[i]:.3f}" for i in top5_idx])
            print(f"  {prefix} | layer_weights top5: {top5_str}")

        if self.use_wandb:
            import wandb
            wandb_dict = {"val/epoch": self.current_epoch}
            # Stage-3 classification metrics
            wandb_keys = [
                "loss", "loss_eot", "loss_hold", "loss_bot", "loss_bc",
                "loss_vad", "loss_fvad", "loss_codebook", "perplexity",
                "eot_auc", "hold_auc", "bot_auc", "bc_auc",
                "eot_f1", "hold_f1", "bot_f1", "bc_f1",
                "eot_precision", "hold_precision", "bot_precision", "bc_precision",
                "eot_recall", "hold_recall", "bot_recall", "bc_recall",
                "vad_acc", "fvad_auc", "fvad_acc",
                # Stage-1 dual-task metrics
                "audio_ppl", "audio_ppl_swb", "audio_ppl_oto",
                "audio_loss_swb", "audio_loss_oto",
                "text_ppl", "text_loss", "text_token_acc", "text_wer",
                "combined_metric",
            ]
            for key in wandb_keys:
                if key in metrics:
                    wandb_dict[f"val/{key}"] = metrics[key]
            for key, val in metrics.items():
                if key.startswith("codebooks/"):
                    wandb_dict[f"val/{key}"] = val
            if hasattr(self.model, 'layer_weights'):
                weights = torch.softmax(self.model.layer_weights, dim=0).detach().cpu().numpy()
                for i, w in enumerate(weights):
                    wandb_dict[f"layer_weights/L{i}"] = float(w)
            wandb.log(wandb_dict, step=self.global_step)

    def _check_improvement(self, val_metrics):
        """Check if validation metrics improved (lower val_loss = better for all stages)."""
        if self.config.training.stage in ("stage2", "stage2_dual_task"):
            current_metric = val_metrics.get("audio_ppl", val_metrics.get("loss", float('inf')))
            metric_name = "audio_ppl"
            improved = current_metric < self.best_metric
            if improved:
                extra = ""
                if "text_ppl" in val_metrics:
                    extra = f" | text_ppl={val_metrics['text_ppl']:.2f}"
                print(f"  [OK] New best {metric_name}: {self.best_metric:.4f} -> {current_metric:.4f}{extra}")
                self.best_metric = current_metric
        else:
            current_metric = val_metrics.get("loss", float('inf'))
            improved = current_metric < self.best_metric
            if improved:
                extras = []
                for task in ["eot_auc", "bot_auc", "hold_auc", "bc_auc",
                             "eot_f1", "bot_f1", "hold_f1", "bc_f1", "fvad_auc"]:
                    if task in val_metrics:
                        extras.append(f"{task}={val_metrics[task]:.4f}")
                extra_str = f" | {' | '.join(extras)}" if extras else ""
                print(f"  [OK] New best val_loss: {self.best_metric:.4f} -> {current_metric:.4f}{extra_str}")
                self.best_metric = current_metric

        return improved

    def _compute_boundary_ppl(self, cb_logits_ch0, cb_logits_ch1, cb_targets_ch0, cb_targets_ch1, batch):
        """Compute per-frame codebook CE split by boundary vs non-boundary frames.

        Returns (boundary_ce, nonboundary_ce) -- 1-D tensors of per-frame CE values.
        """
        B, T_cb, K, V = cb_logits_ch0.shape

        per_frame_ce = torch.zeros(B, T_cb, device=cb_logits_ch0.device)
        for k in range(K):
            ce_ch0 = F.cross_entropy(
                cb_logits_ch0[:, :, k, :].reshape(-1, V),
                cb_targets_ch0[:, :, k].reshape(-1),
                reduction='none',
            ).reshape(B, T_cb)
            ce_ch1 = F.cross_entropy(
                cb_logits_ch1[:, :, k, :].reshape(-1, V),
                cb_targets_ch1[:, :, k].reshape(-1),
                reduction='none',
            ).reshape(B, T_cb)
            per_frame_ce += (ce_ch0 + ce_ch1) / 2.0
        per_frame_ce /= K

        # Use EOT/BOT as boundary markers (prefer new labels, fall back to legacy)
        boundary_mask = torch.zeros(B, T_cb, dtype=torch.bool, device=cb_logits_ch0.device)
        for label in ["eot", "bot", "end", "start"]:
            for ch in ["ch0", "ch1"]:
                key = f"{label}_{ch}"
                if key in batch:
                    boundary_mask |= batch[key][:B, :T_cb].to(cb_logits_ch0.device) > 0.1

        return per_frame_ce[boundary_mask], per_frame_ce[~boundary_mask]

    def _save_best_checkpoint(self):
        """Save best checkpoint, keeping top 3."""
        ckpt_dir = Path(self.config.training.checkpoint_dir)

        # Rotate: best_3.pt -> delete, best_2.pt -> best_3.pt, best.pt -> best_2.pt
        old_3 = ckpt_dir / "best_3.pt"
        old_2 = ckpt_dir / "best_2.pt"
        old_1 = ckpt_dir / "best.pt"

        if old_3.exists():
            old_3.unlink()
        if old_2.exists():
            old_2.rename(old_3)
        if old_1.exists():
            old_1.rename(old_2)

        # Save new best
        self._save_checkpoint("best.pt")

        print(f"  Saved best.pt (step {self.global_step}, val_loss={self.best_metric:.4f}), keeping top 3")

    def _save_checkpoint(self, filename):
        """Save checkpoint."""
        ckpt_path = Path(self.config.training.checkpoint_dir) / filename
        save_checkpoint(
            path=str(ckpt_path),
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            global_step=self.global_step,
            epoch=self.current_epoch,
            best_metric=self.best_metric,
            config_dict=self.config.to_dict(),
        )
