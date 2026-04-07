"""
DualChannelAudioEmbedding: Converts Mimi codebook indices to Qwen-compatible embeddings.

16 separate embedding tables (8 per channel) - encodes channel identity in embedding subspace.
Summed per frame -> single 896-dim vector matching Qwen's hidden dimension.
"""

import torch
import torch.nn as nn


class DualChannelAudioEmbedding(nn.Module):
    """
    Dual-channel audio embedding with per-channel codebook tables.

    Architecture:
      - 16 independent nn.Embedding(2049, 896) tables (8 for ch0, 8 for ch1)
      - Vocab size 2049 = 2048 Mimi codes + 1 padding/silence token
      - Per frame: look up 16 vectors (8 from ch0 tables, 8 from ch1 tables), sum all

    Args:
        num_codebooks: Number of codebooks per channel (default: 8 for Mimi)
        codebook_size: Vocabulary size per codebook (default: 2049)
        hidden_dim: Output embedding dimension (default: 896 for Qwen-0.5B)
    """

    def __init__(
        self,
        num_codebooks: int = 8,
        codebook_size: int = 2049,
        hidden_dim: int = 896,
    ):
        super().__init__()
        self.num_codebooks = num_codebooks
        self.codebook_size = codebook_size
        self.hidden_dim = hidden_dim

        # Channel 0 embedding tables (8 separate tables)
        self.embeddings_ch0 = nn.ModuleList([
            nn.Embedding(codebook_size, hidden_dim)
            for _ in range(num_codebooks)
        ])

        # Channel 1 embedding tables (8 separate tables)
        self.embeddings_ch1 = nn.ModuleList([
            nn.Embedding(codebook_size, hidden_dim)
            for _ in range(num_codebooks)
        ])

    def forward(self, codes_ch0: torch.Tensor, codes_ch1: torch.Tensor) -> torch.Tensor:
        """
        Convert dual-channel codebook indices to summed embeddings.

        Args:
            codes_ch0: [B, T, 8] int64, codebook indices for channel 0
            codes_ch1: [B, T, 8] int64, codebook indices for channel 1

        Returns:
            embeddings: [B, T, 896] float32, summed embeddings per frame
        """
        B, T, K = codes_ch0.shape
        assert K == self.num_codebooks, f"Expected {self.num_codebooks} codebooks, got {K}"
        assert codes_ch1.shape == codes_ch0.shape, "Channel 0 and 1 must have same shape"

        # Look up embeddings for all 8 codebooks in channel 0
        embs_ch0 = [
            self.embeddings_ch0[k](codes_ch0[:, :, k])  # [B, T, 896]
            for k in range(self.num_codebooks)
        ]

        # Look up embeddings for all 8 codebooks in channel 1
        embs_ch1 = [
            self.embeddings_ch1[k](codes_ch1[:, :, k])  # [B, T, 896]
            for k in range(self.num_codebooks)
        ]

        # Sum all 16 embeddings per frame
        summed = sum(embs_ch0 + embs_ch1)  # [B, T, 896]

        return summed

    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
