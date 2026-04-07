"""
DualChannelMimiProjection: Projects Mimi encoder continuous features to Qwen hidden dim.

Replaces DualChannelAudioEmbedding when using continuous Mimi features instead of
discrete codebook lookups. Concatenates both channels and projects via a 2-layer MLP.

Input:  feat_ch0 [B, T, 512] + feat_ch1 [B, T, 512] -> concat -> [B, T, 1024]
Output: [B, T, 896] (matches Qwen hidden dim)
"""

import torch
import torch.nn as nn


class DualChannelMimiProjection(nn.Module):
    """
    Projects dual-channel Mimi encoder features into Qwen's embedding space.

    Concatenates ch0 and ch1 features (implicit channel identity from position),
    then applies a 2-layer MLP with GELU activation.

    Args:
        mimi_dim: Mimi encoder output dimension (default: 512)
        hidden_dim: Target dimension matching Qwen hidden size (default: 896)
    """

    def __init__(self, mimi_dim: int = 512, hidden_dim: int = 896):
        super().__init__()
        self.mimi_dim = mimi_dim
        self.hidden_dim = hidden_dim

        self.proj = nn.Sequential(
            nn.Linear(mimi_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, feat_ch0: torch.Tensor, feat_ch1: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feat_ch0: [B, T, 512] continuous Mimi encoder features for channel 0
            feat_ch1: [B, T, 512] continuous Mimi encoder features for channel 1

        Returns:
            projected: [B, T, 896] embeddings ready for Qwen backbone
        """
        combined = torch.cat([feat_ch0, feat_ch1], dim=-1)  # [B, T, 1024]
        return self.proj(combined)  # [B, T, 896]

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
