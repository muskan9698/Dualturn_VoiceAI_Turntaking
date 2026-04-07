"""
Loss functions for turn-taking model training.

- codebook_loss: Cross-entropy for next-codebook prediction (Stage 2)
- focal_loss: Focal loss for binary classification with extreme imbalance
- soft_dice_loss: Dice loss for sparse event prediction (EOT/HOLD/BOT)
- combined_loss: Multi-task loss aggregation (Stage 3)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def codebook_loss(
    logits_ch0: torch.Tensor,
    logits_ch1: torch.Tensor,
    targets_ch0: torch.Tensor,
    targets_ch1: torch.Tensor,
    codebook_weights: torch.Tensor = None,
) -> torch.Tensor:
    """
    Cross-entropy loss for codebook prediction with optional per-codebook weighting.

    Args:
        logits_ch0: [B, T, 8, 2049] predicted logits for channel 0
        logits_ch1: [B, T, 8, 2049] predicted logits for channel 1
        targets_ch0: [B, T, 8] ground truth indices for channel 0
        targets_ch1: [B, T, 8] ground truth indices for channel 1
        codebook_weights: [8] per-codebook weights (e.g., [10,1,1,1,1,1,1,1]).
                         None = equal weighting across all codebooks.

    Returns:
        loss: scalar, weighted sum of per-codebook cross-entropy losses
    """
    B, T, K, V = logits_ch0.shape
    assert K == 8, f"Expected 8 codebooks, got {K}"
    assert V == 2049, f"Expected vocab size 2049, got {V}"

    if codebook_weights is None:
        logits_ch0_flat = logits_ch0.reshape(-1, V)
        logits_ch1_flat = logits_ch1.reshape(-1, V)
        targets_ch0_flat = targets_ch0.reshape(-1)
        targets_ch1_flat = targets_ch1.reshape(-1)
        loss_ch0 = F.cross_entropy(logits_ch0_flat, targets_ch0_flat, reduction='mean')
        loss_ch1 = F.cross_entropy(logits_ch1_flat, targets_ch1_flat, reduction='mean')
        return loss_ch0 + loss_ch1

    total_loss = 0.0
    weight_sum = codebook_weights.sum()
    for k in range(K):
        w = codebook_weights[k] / weight_sum  # normalize so weights sum to 1
        loss_k_ch0 = F.cross_entropy(
            logits_ch0[:, :, k, :].reshape(-1, V),
            targets_ch0[:, :, k].reshape(-1),
            reduction='mean',
        )
        loss_k_ch1 = F.cross_entropy(
            logits_ch1[:, :, k, :].reshape(-1, V),
            targets_ch1[:, :, k].reshape(-1),
            reduction='mean',
        )
        total_loss = total_loss + w * (loss_k_ch0 + loss_k_ch1)

    return total_loss


def per_codebook_losses(
    logits_ch0: torch.Tensor,
    logits_ch1: torch.Tensor,
    targets_ch0: torch.Tensor,
    targets_ch1: torch.Tensor,
) -> dict[str, float]:
    """
    Compute cross-entropy loss per codebook per channel.

    Returns a dict with keys like 'cb0_ch0', 'cb0_ch1', ..., 'cb7_ch0', 'cb7_ch1',
    and averaged keys 'cb0_avg', ..., 'cb7_avg' for per-codebook averages.

    Args:
        logits_ch0: [B, T, 8, 2049] predicted logits for channel 0
        logits_ch1: [B, T, 8, 2049] predicted logits for channel 1
        targets_ch0: [B, T, 8] ground truth indices for channel 0
        targets_ch1: [B, T, 8] ground truth indices for channel 1

    Returns:
        Dict mapping codebook/channel keys to scalar loss values
    """
    B, T, K, V = logits_ch0.shape
    losses = {}

    for k in range(K):
        logits_k_ch0 = logits_ch0[:, :, k, :].reshape(-1, V)
        logits_k_ch1 = logits_ch1[:, :, k, :].reshape(-1, V)
        targets_k_ch0 = targets_ch0[:, :, k].reshape(-1)
        targets_k_ch1 = targets_ch1[:, :, k].reshape(-1)

        loss_ch0 = F.cross_entropy(logits_k_ch0, targets_k_ch0, reduction='mean').item()
        loss_ch1 = F.cross_entropy(logits_k_ch1, targets_k_ch1, reduction='mean').item()

        losses[f"cb{k}_ch0"] = loss_ch0
        losses[f"cb{k}_ch1"] = loss_ch1
        losses[f"cb{k}_avg"] = (loss_ch0 + loss_ch1) / 2.0

    return losses


def focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 2.0,
    alpha: float = 0.75,
) -> torch.Tensor:
    """
    Focal loss for binary classification with extreme class imbalance.

    Handles soft labels (targets in [0, 1]).
    Down-weights easy negatives, focuses on hard examples.

    Formula:
        FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)
        where p_t = p if y=1, else 1-p

    Args:
        logits: [B, T, 2] raw logits for [ch0, ch1]
        targets: [B, T, 2] soft labels in [0, 1] for [ch0, ch1]
        gamma: focusing parameter (default: 2.0)
        alpha: class balancing (default: 0.75 for positive class)

    Returns:
        loss: scalar, mean focal loss over all frames and channels
    """
    # Compute probabilities
    probs = torch.sigmoid(logits)  # [B, T, 2]

    # Compute p_t: probability of the true class
    # For soft labels: p_t = y*p + (1-y)*(1-p)
    p_t = targets * probs + (1 - targets) * (1 - probs)

    # Focal weight: (1 - p_t)^gamma
    focal_weight = (1 - p_t) ** gamma

    # Binary cross-entropy: -log(p_t)
    bce = -(targets * torch.log(probs + 1e-8) + (1 - targets) * torch.log(1 - probs + 1e-8))

    # Alpha weighting: alpha for positive class, (1-alpha) for negative
    alpha_weight = targets * alpha + (1 - targets) * (1 - alpha)

    # Focal loss
    loss = alpha_weight * focal_weight * bce

    return loss.mean()


def soft_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    smooth: float = 1e-6,
) -> torch.Tensor:
    """
    Soft Dice loss for sparse binary classification with soft labels.

    Computes set-level overlap rather than per-frame loss, making it robust
    to extreme class imbalance. Bounded in [0, 1] regardless of positive ratio.

    Formula: 1 - (2 * sum(p * y) + eps) / (sum(p^2) + sum(y^2) + eps)

    Args:
        logits: [B, T, 2] raw logits for [ch0, ch1]
        targets: [B, T, 2] soft labels in [0, 1] for [ch0, ch1]
        smooth: numerical stability constant

    Returns:
        loss: scalar in [0, 1]
    """
    probs = torch.sigmoid(logits)
    intersection = (probs * targets).sum()
    denominator = (probs * probs).sum() + (targets * targets).sum()
    dice = (2.0 * intersection + smooth) / (denominator + smooth)
    return 1.0 - dice


def future_vad_loss(
    vad_logits_ch0: torch.Tensor,
    vad_logits_ch1: torch.Tensor,
    vad_targets_ch0: torch.Tensor,
    vad_targets_ch1: torch.Tensor,
) -> torch.Tensor:
    """
    BCE loss for future VAD prediction (legacy single-frame version).
    """
    loss_ch0 = F.binary_cross_entropy_with_logits(
        vad_logits_ch0, vad_targets_ch0, reduction='mean'
    )
    loss_ch1 = F.binary_cross_entropy_with_logits(
        vad_logits_ch1, vad_targets_ch1, reduction='mean'
    )
    return (loss_ch0 + loss_ch1) / 2.0


def compute_fvad_targets(
    vad_ch0: torch.Tensor,
    vad_ch1: torch.Tensor,
    bin_edges: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute binned future VAD targets from binary VAD labels.

    Uses cumulative sums for O(T) efficiency.

    Bins are defined by edges: [3, 6, 12, 25] means
      bin0: t+1..t+3   (240ms)
      bin1: t+4..t+6   (240ms)
      bin2: t+7..t+12  (480ms)
      bin3: t+13..t+25 (1040ms)

    Args:
        vad_ch0: [B, T] binary VAD for channel 0
        vad_ch1: [B, T] binary VAD for channel 1
        bin_edges: end offsets for each bin (e.g. [3, 6, 12, 25])

    Returns:
        targets: [B, T, num_bins*2] soft targets in [0, 1]
                 layout: [ch0_bin0, ..., ch0_binN, ch1_bin0, ..., ch1_binN]
        mask: [B, T] boolean -- True for frames with enough future context
    """
    B, T = vad_ch0.shape
    num_bins = len(bin_edges)
    device = vad_ch0.device

    targets = torch.zeros(B, T, num_bins * 2, device=device)
    max_offset = bin_edges[-1]
    valid_T = T - max_offset

    if valid_T <= 0:
        return targets, torch.zeros(B, T, dtype=torch.bool, device=device)

    pad_ch0 = F.pad(vad_ch0.float(), (1, 0))          # [B, T+1]
    pad_ch1 = F.pad(vad_ch1.float(), (1, 0))
    cs0 = torch.cumsum(pad_ch0, dim=1)                 # [B, T+1]
    cs1 = torch.cumsum(pad_ch1, dim=1)

    arange = torch.arange(valid_T, device=device)       # [valid_T]
    prev_edge = 0
    for b_idx, edge in enumerate(bin_edges):
        start_off = prev_edge + 1
        bin_size = edge - start_off + 1
        idx_end = arange + edge + 1
        idx_start = arange + start_off

        targets[:, :valid_T, b_idx] = (cs0[:, idx_end] - cs0[:, idx_start]) / bin_size
        targets[:, :valid_T, num_bins + b_idx] = (cs1[:, idx_end] - cs1[:, idx_start]) / bin_size
        prev_edge = edge

    mask = torch.zeros(B, T, dtype=torch.bool, device=device)
    mask[:, :valid_T] = True
    return targets, mask


def fvad_projection_loss(
    fvad_logits: torch.Tensor,
    fvad_targets: torch.Tensor,
    fvad_mask: torch.Tensor = None,
) -> torch.Tensor:
    """
    BCE loss for binned future VAD projection with per-frame masking.

    Args:
        fvad_logits:  [B, T, num_bins*2] raw logits
        fvad_targets: [B, T, num_bins*2] soft targets in [0, 1]
        fvad_mask:    [B, T] boolean -- True = valid frame
    """
    per_element = F.binary_cross_entropy_with_logits(
        fvad_logits, fvad_targets, reduction='none'
    )
    if fvad_mask is not None:
        mask_exp = fvad_mask.unsqueeze(-1).expand_as(per_element)
        n_valid = mask_exp.sum().clamp(min=1)
        return (per_element * mask_exp).sum() / n_valid
    return per_element.mean()


def combined_loss(
    # New context-aware task logits/targets
    eot_logits: torch.Tensor = None,
    eot_targets: torch.Tensor = None,
    hold_logits: torch.Tensor = None,
    hold_targets: torch.Tensor = None,
    bot_logits: torch.Tensor = None,
    bot_targets: torch.Tensor = None,
    bc_logits: torch.Tensor = None,
    bc_targets: torch.Tensor = None,
    # Dense tasks
    vad_logits_ch0: torch.Tensor = None,
    vad_logits_ch1: torch.Tensor = None,
    vad_targets_ch0: torch.Tensor = None,
    vad_targets_ch1: torch.Tensor = None,
    fvad_logits: torch.Tensor = None,
    fvad_targets: torch.Tensor = None,
    fvad_mask: torch.Tensor = None,
    # Codebook
    codebook_logits_ch0: torch.Tensor = None,
    codebook_logits_ch1: torch.Tensor = None,
    codebook_targets_ch0: torch.Tensor = None,
    codebook_targets_ch1: torch.Tensor = None,
    # Weights
    weight_eot: float = 1.0,
    weight_hold: float = 1.0,
    weight_bot: float = 1.0,
    weight_bc: float = 1.0,
    weight_vad: float = 1.0,
    weight_fvad: float = 1.0,
    weight_codebook: float = 0.0,
    sparse_loss_type: str = "focal",
    sparse_pos_weight: float = 20.0,
    bc_pos_weight: float = 5.0,
    eot_pos_weight: float = None,
    hold_pos_weight: float = None,
    bot_pos_weight: float = None,
    eot_alpha: float = 0.75,
    hold_alpha: float = 0.60,
    bot_alpha: float = 0.80,
    bc_alpha: float = 0.80,
    focal_gamma_sparse: float = 2.0,
    # Legacy args (backward compat -- ignored if new args present)
    end_logits: torch.Tensor = None,
    end_targets: torch.Tensor = None,
    start_logits: torch.Tensor = None,
    start_targets: torch.Tensor = None,
    shift_logits: torch.Tensor = None,
    shift_targets: torch.Tensor = None,
    weight_end: float = 0.0,
    weight_start: float = 0.0,
    weight_shift: float = 0.0,
    gamma: float = 2.0,
    alpha: float = 0.75,
) -> tuple[torch.Tensor, dict]:
    """
    Combined multi-task loss for Stage 3 turn-taking training.

    Sparse events (EOT, HOLD, BOT) use weighted BCE with pos_weight for
    class imbalance. Semi-dense (BC) and dense (VAD) use standard BCE.
    FVAD uses masked BCE. Codebook uses CE (auxiliary).

    Legacy end/start/shift args fall back to focal loss for backward compat.
    """
    loss_dict = {}
    total_loss = 0.0

    # --- Sparse events ---
    _sparse_tasks = [
        ("eot", eot_logits, eot_targets, weight_eot, eot_pos_weight, eot_alpha),
        ("hold", hold_logits, hold_targets, weight_hold, hold_pos_weight, hold_alpha),
        ("bot", bot_logits, bot_targets, weight_bot, bot_pos_weight, bot_alpha),
        ("bc", bc_logits, bc_targets, weight_bc, bc_pos_weight, bc_alpha),
    ]

    for name, logits, targets, weight, pw, alpha in _sparse_tasks:
        if weight <= 0 or logits is None or targets is None:
            continue
        if sparse_loss_type == "focal":
            loss_val = focal_loss(logits, targets, gamma=focal_gamma_sparse, alpha=alpha)
        else:
            _pw = torch.tensor([pw or sparse_pos_weight], device=logits.device)
            loss_val = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=_pw)
        total_loss = total_loss + weight * loss_val
        loss_dict[f"loss_{name}"] = loss_val.item()

    # --- Dense: VAD BCE ---
    if weight_vad > 0 and vad_logits_ch0 is not None and vad_targets_ch0 is not None:
        vad_logits_stacked = torch.stack([vad_logits_ch0, vad_logits_ch1], dim=-1)
        vad_targets_stacked = torch.stack([vad_targets_ch0, vad_targets_ch1], dim=-1)
        loss_vad = F.binary_cross_entropy_with_logits(vad_logits_stacked, vad_targets_stacked)
        total_loss = total_loss + weight_vad * loss_vad
        loss_dict["loss_vad"] = loss_vad.item()

    # --- FVAD: masked BCE ---
    if weight_fvad > 0 and fvad_logits is not None and fvad_targets is not None:
        loss_fv = fvad_projection_loss(fvad_logits, fvad_targets, fvad_mask)
        total_loss = total_loss + weight_fvad * loss_fv
        loss_dict["loss_fvad"] = loss_fv.item()

    # --- Codebook: CE (auxiliary) ---
    if weight_codebook > 0 and codebook_logits_ch0 is not None:
        assert all(x is not None for x in [codebook_logits_ch1, codebook_targets_ch0, codebook_targets_ch1])
        loss_cb = codebook_loss(
            codebook_logits_ch0, codebook_logits_ch1,
            codebook_targets_ch0, codebook_targets_ch1,
        )
        total_loss = total_loss + weight_codebook * loss_cb
        loss_dict["loss_codebook"] = loss_cb.item()

    # --- Legacy backward compat: focal loss for old end/start/shift ---
    if weight_end > 0 and end_logits is not None and end_targets is not None:
        loss_end = focal_loss(end_logits, end_targets, gamma=gamma, alpha=alpha)
        total_loss = total_loss + weight_end * loss_end
        loss_dict["loss_end"] = loss_end.item()

    if weight_start > 0 and start_logits is not None and start_targets is not None:
        loss_start = focal_loss(start_logits, start_targets, gamma=gamma, alpha=alpha)
        total_loss = total_loss + weight_start * loss_start
        loss_dict["loss_start"] = loss_start.item()

    if weight_shift > 0 and shift_logits is not None and shift_targets is not None:
        loss_shift = focal_loss(shift_logits, shift_targets, gamma=gamma, alpha=alpha)
        total_loss = total_loss + weight_shift * loss_shift
        loss_dict["loss_shift"] = loss_shift.item()

    loss_dict["loss_total"] = total_loss.item() if isinstance(total_loss, torch.Tensor) else total_loss

    return total_loss, loss_dict


# Backward compatibility alias
def combined_stage3_loss(
    shift_logits: torch.Tensor,
    shift_targets: torch.Tensor,
    codebook_logits_ch0: torch.Tensor,
    codebook_logits_ch1: torch.Tensor,
    codebook_targets_ch0: torch.Tensor,
    codebook_targets_ch1: torch.Tensor,
    lambda_aux: float = 0.1,
    gamma: float = 2.0,
    alpha: float = 0.75,
) -> tuple[torch.Tensor, dict]:
    """Backward compatibility wrapper for combined_loss with Stage 3 defaults."""
    return combined_loss(
        shift_logits=shift_logits,
        shift_targets=shift_targets,
        codebook_logits_ch0=codebook_logits_ch0,
        codebook_logits_ch1=codebook_logits_ch1,
        codebook_targets_ch0=codebook_targets_ch0,
        codebook_targets_ch1=codebook_targets_ch1,
        weight_shift=1.0,
        weight_codebook=lambda_aux,
        gamma=gamma,
        alpha=alpha,
    )
