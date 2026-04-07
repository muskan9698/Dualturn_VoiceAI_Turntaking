"""
AudioAdapter: Single causal transformer layer between backbone and DepthPredictor.

Separates audio-specific processing from shared backbone representations.
The residual connections force the backbone to retain audio information
(the adapter provides a correction, not a replacement).

Architecture:
  Pre-norm -> CausalSelfAttention -> Residual
  Pre-norm -> FFN                 -> Residual

~6.9M parameters with default config (hidden_dim=896, num_heads=8, ff_dim=2048).
No positional encoding -- backbone's RoPE already bakes position into hidden states.
"""

import torch
import torch.nn as nn


class AudioAdapter(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 896,
        num_heads: int = 8,
        ff_dim: int = 2048,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def _get_causal_mask(self, T: int, device: torch.device) -> torch.Tensor:
        mask = torch.full((T, T), float("-inf"), device=device)
        mask = torch.triu(mask, diagonal=1)
        return mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, hidden_dim] audio hidden states from backbone

        Returns:
            [B, T, hidden_dim] adapted hidden states for DepthPredictor
        """
        T = x.size(1)
        causal_mask = self._get_causal_mask(T, x.device)

        normed = self.norm1(x)
        attn_out, _ = self.self_attn(normed, normed, normed, attn_mask=causal_mask)
        x = x + self.dropout(attn_out)

        normed = self.norm2(x)
        x = x + self.dropout(self.ff(normed))

        return x

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
