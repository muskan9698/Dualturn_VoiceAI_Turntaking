"""
TransformerBackbone: Lightweight causal transformer trained from scratch.

Tests whether the LLM's pretrained text knowledge matters, or if a
purpose-built ~100M transformer with proper positional embeddings
achieves comparable turn-taking performance.

Architecture:
  Input [B, T, 896] + Sinusoidal PosEmb -> 10x CausalTransformerBlock -> [B, T, 896]

  Each block:
    Pre-LayerNorm -> CausalMultiHeadAttention -> Residual
    Pre-LayerNorm -> SwiGLU FFN               -> Residual

  ~98M trainable params (vs ~500M for Qwen-0.5B, ~5.4M for LSTM).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPositionalEmbedding(nn.Module):
    """Fixed sinusoidal positional embeddings (Vaswani et al., 2017)."""

    def __init__(self, hidden_dim: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, hidden_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, hidden_dim, 2, dtype=torch.float)
            * (-math.log(10000.0) / hidden_dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, D]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class SwiGLU(nn.Module):
    """SwiGLU activation (Shazeer, 2020) -- same as Qwen/LLaMA FFN."""

    def __init__(self, hidden_dim: int, ff_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_dim, ff_dim, bias=False)
        self.up_proj = nn.Linear(hidden_dim, ff_dim, bias=False)
        self.down_proj = nn.Linear(ff_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class CausalTransformerBlock(nn.Module):
    """Pre-norm transformer block with causal attention and SwiGLU FFN."""

    def __init__(self, hidden_dim: int, num_heads: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = SwiGLU(hidden_dim, ff_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h, _ = self.self_attn(h, h, h, attn_mask=attn_mask)
        x = x + self.dropout(h)

        h = self.norm2(x)
        x = x + self.dropout(self.ffn(h))
        return x


class TransformerBackbone(nn.Module):
    """
    Causal transformer backbone with sinusoidal positional embeddings.

    Default config: 10 layers, 14 heads, ff_dim=3584 -> ~98M params.
    Same interface as QwenBackbone and LSTMBackbone.
    """

    def __init__(
        self,
        input_dim: int = 896,
        num_layers: int = 10,
        num_heads: int = 14,
        ff_dim: int = 3584,
        dropout: float = 0.1,
        max_len: int = 4096,
    ):
        super().__init__()
        self.hidden_size = input_dim

        self.pos_emb = SinusoidalPositionalEmbedding(input_dim, max_len)
        self.input_dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList([
            CausalTransformerBlock(input_dim, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(input_dim)

        self._init_weights()

        total = sum(p.numel() for p in self.parameters())
        print(f"TransformerBackbone: {total:,} params "
              f"({num_layers}L, {num_heads}H, ff={ff_dim}, d={input_dim})")

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _get_causal_mask(self, T: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        mask = torch.full((T, T), float("-inf"), device=device, dtype=dtype)
        mask = torch.triu(mask, diagonal=1)
        return mask

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor = None,
        use_cache: bool = False,
        output_all_hidden_states: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            inputs_embeds: [B, T, 896]
        Returns:
            [B, T, 896] or tuple of hidden states if output_all_hidden_states
        """
        x = self.pos_emb(inputs_embeds)
        x = self.input_dropout(x)

        T = x.size(1)
        causal_mask = self._get_causal_mask(T, x.device, x.dtype)

        all_hidden = [x] if output_all_hidden_states else None

        for layer in self.layers:
            x = layer(x, causal_mask)
            if output_all_hidden_states:
                all_hidden.append(x)

        x = self.final_norm(x)

        if output_all_hidden_states:
            all_hidden[-1] = x
            return tuple(all_hidden)
        return x
