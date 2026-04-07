"""
Checkpoint saving and loading utilities.
"""

import torch
from pathlib import Path
from typing import Optional, Dict, Any


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    global_step: int,
    epoch: int,
    best_metric: float,
    config_dict: Dict[str, Any],
) -> None:
    """
    Save full training state.

    Args:
        path: Path to save checkpoint
        model: Model to save
        optimizer: Optimizer to save
        scheduler: LR scheduler to save (can be None)
        global_step: Current training step
        epoch: Current epoch
        best_metric: Best validation metric so far
        config_dict: Config dictionary (for reproducibility)
    """
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "global_step": global_step,
        "epoch": epoch,
        "best_metric": best_metric,
        "config": config_dict,
    }

    # Create parent directory if needed
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    torch.save(checkpoint, path)
    print(f"[OK] Checkpoint saved: {path}")


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Load training state from checkpoint.

    Args:
        path: Path to checkpoint file
        model: Model to load weights into
        optimizer: Optimizer to load state into (optional)
        scheduler: Scheduler to load state into (optional)
        device: Device to load tensors to

    Returns:
        Dictionary with training state:
        - global_step: Training step
        - epoch: Epoch number
        - best_metric: Best validation metric
        - config: Original config dictionary
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=device, weights_only=False)

    # Load model weights (strict=False to allow new heads added after checkpoint was saved)
    missing, unexpected = model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    if missing:
        print(f"  Note: {len(missing)} new parameters initialized randomly: {missing}")
    if unexpected:
        print(f"  Warning: {len(unexpected)} unexpected keys in checkpoint: {unexpected}")

    # Load optimizer state (if provided)
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    # Load scheduler state (if provided)
    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    print(f"[OK] Checkpoint loaded: {path}")
    print(f"  Step: {checkpoint['global_step']}, Epoch: {checkpoint['epoch']}, Best metric: {checkpoint['best_metric']:.4f}")

    return {
        "global_step": checkpoint.get("global_step", 0),
        "epoch": checkpoint.get("epoch", 0),
        "best_metric": checkpoint.get("best_metric", float('inf')),
        "config": checkpoint.get("config", {}),
    }
