"""
LSTMBackbone: Lightweight LSTM baseline replacing the Qwen LLM backbone.

Tests whether a simple temporal model suffices for turn-taking,
or if the 0.5B LLM provides essential representational capacity.

Architecture:
  Input [B, T, 896] -> LayerNorm -> BiLSTM (2 layers, 512 hidden) -> Linear -> [B, T, 896]

~8.4M trainable params vs ~500M for Qwen.
"""

import torch
import torch.nn as nn


class LSTMBackbone(nn.Module):
    def __init__(
        self,
        input_dim: int = 896,
        hidden_dim: int = 512,
        num_layers: int = 2,
        dropout: float = 0.1,
        bidirectional: bool = True,
    ):
        super().__init__()
        self.hidden_size = input_dim
        self.hidden_dim = hidden_dim
        self.bidirectional = bidirectional

        self.norm = nn.LayerNorm(input_dim)

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        lstm_out_dim = hidden_dim * 2 if bidirectional else hidden_dim
        self.proj = nn.Linear(lstm_out_dim, input_dim)

        total = sum(p.numel() for p in self.parameters())
        print(f"LSTMBackbone: {total:,} params "
              f"({num_layers}L, {hidden_dim}H, {'bi' if bidirectional else 'uni'})")

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor = None,
        use_cache: bool = False,
        output_all_hidden_states: bool = False,
    ) -> torch.Tensor:
        x = self.norm(inputs_embeds)
        x, _ = self.lstm(x)
        x = self.proj(x)

        if output_all_hidden_states:
            return (x,)
        return x
