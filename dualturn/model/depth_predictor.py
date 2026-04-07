"""
SequentialMLPDepthPredictor: Predicts 8 Mimi codebooks sequentially per channel.

Uses running-sum conditioning: each step k sees embeddings of codebooks 0..k-1.
Models RVQ residual structure where codebook k depends on 0..k-1.
"""

import torch
import torch.nn as nn


class SequentialMLPDepthPredictor(nn.Module):
    """
    Sequential MLP for predicting 8 codebooks per channel with inter-codebook conditioning.

    For each channel:
      context = Linear(h_t, depth_dim)
      Step 0: MLP(context) -> logits_cb0
      Step 1: MLP(context + Emb_0(CB0)) -> logits_cb1
      ...
      Step k: MLP(context + sum(Emb_j(CB_j) for j in 0..k-1)) -> logits_cbk

    Architecture:
      - 2 context projections (one per channel): Linear(896, depth_dim)
      - 8 conditioning embeddings: Embedding(2049, depth_dim)
      - Shared MLP for all steps and channels: Linear -> GELU -> Linear

    Targets next frame: h[:, t] predicts codes[:, t+1]

    Args:
        hidden_dim: Input dimension from Qwen (default: 896)
        depth_dim: Dimension for depth space (default: 512)
        num_codebooks: Number of codebooks per channel (default: 8)
        codebook_size: Vocabulary size per codebook (default: 2049)
    """

    def __init__(
        self,
        hidden_dim: int = 896,
        depth_dim: int = 512,
        num_codebooks: int = 8,
        codebook_size: int = 2049,
        per_codebook_heads: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.depth_dim = depth_dim
        self.num_codebooks = num_codebooks
        self.codebook_size = codebook_size
        self.per_codebook_heads = per_codebook_heads

        # Context projections (separate per channel)
        self.context_proj_ch0 = nn.Linear(hidden_dim, depth_dim)
        self.context_proj_ch1 = nn.Linear(hidden_dim, depth_dim)

        # Conditioning embeddings (one per codebook level, shared across channels)
        self.conditioning_embeds = nn.ModuleList([
            nn.Embedding(codebook_size, depth_dim)
            for _ in range(num_codebooks)
        ])

        if per_codebook_heads:
            self.shared_feat = nn.Sequential(
                nn.Linear(depth_dim, depth_dim),
                nn.GELU(),
            )
            self.cb_heads = nn.ModuleList([
                nn.Linear(depth_dim, codebook_size)
                for _ in range(num_codebooks)
            ])
            self.mlp = None
        else:
            self.mlp = nn.Sequential(
                nn.Linear(depth_dim, depth_dim),
                nn.GELU(),
                nn.Linear(depth_dim, codebook_size),
            )
            self.shared_feat = None
            self.cb_heads = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_codes_ch0: torch.Tensor,
        target_codes_ch1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Predict next-frame codebooks for both channels with teacher forcing.

        Args:
            hidden_states: [B, T, 896] hidden states from Qwen
            target_codes_ch0: [B, T, 8] ground truth codes for channel 0 (teacher forcing)
            target_codes_ch1: [B, T, 8] ground truth codes for channel 1 (teacher forcing)

        Returns:
            logits_ch0: [B, T-1, 8, 2049] codebook logits for channel 0
            logits_ch1: [B, T-1, 8, 2049] codebook logits for channel 1

        Note: Predicts frame t+1 from hidden state at t, so output is T-1 frames.
        """
        B, T, D = hidden_states.shape
        assert D == self.hidden_dim, f"Expected dim={self.hidden_dim}, got {D}"

        # Use hidden states from positions 0 to T-2 (to predict frames 1 to T-1)
        h = hidden_states[:, :-1, :]  # [B, T-1, 896]

        # Targets are frames 1 to T-1
        targets_ch0 = target_codes_ch0[:, 1:, :]  # [B, T-1, 8]
        targets_ch1 = target_codes_ch1[:, 1:, :]  # [B, T-1, 8]

        T_pred = T - 1

        # Project to depth space (separate for each channel)
        context_ch0 = self.context_proj_ch0(h)  # [B, T-1, depth_dim]
        context_ch1 = self.context_proj_ch1(h)  # [B, T-1, depth_dim]

        # Sequential prediction for channel 0
        logits_ch0 = self._predict_channel(context_ch0, targets_ch0)

        # Sequential prediction for channel 1
        logits_ch1 = self._predict_channel(context_ch1, targets_ch1)

        return logits_ch0, logits_ch1

    def _predict_channel(
        self,
        context: torch.Tensor,
        target_codes: torch.Tensor,
    ) -> torch.Tensor:
        """
        Sequential codebook prediction for one channel with running-sum conditioning.

        Args:
            context: [B, T, depth_dim] projected hidden states
            target_codes: [B, T, 8] ground truth codes for teacher forcing

        Returns:
            logits: [B, T, 8, codebook_size] logits for all 8 codebooks
        """
        B, T, _ = context.shape
        logits_list = []

        # Running sum of conditioning embeddings
        conditioning_sum = torch.zeros_like(context)  # [B, T, depth_dim]

        for k in range(self.num_codebooks):
            mlp_input = context + conditioning_sum  # [B, T, depth_dim]

            if self.per_codebook_heads:
                features = self.shared_feat(mlp_input)
                logits_k = self.cb_heads[k](features)
            else:
                logits_k = self.mlp(mlp_input)  # [B, T, codebook_size]
            logits_list.append(logits_k)

            if k < self.num_codebooks - 1:
                cb_emb_k = self.conditioning_embeds[k](target_codes[:, :, k])  # [B, T, depth_dim]
                conditioning_sum = conditioning_sum + cb_emb_k

        # Stack to [B, T, 8, codebook_size]
        logits = torch.stack(logits_list, dim=2)

        return logits

    def generate_channel(
        self,
        context: torch.Tensor,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """
        Autoregressive codebook generation for one channel (no teacher forcing).

        Uses torch.matmul with contiguous transposed weights to avoid the
        cublasSgemm path (broken in PyTorch 2.10+cu128 for non-contiguous tensors).
        Training uses the normal nn.Linear forward which is unaffected.

        Args:
            context: [B, T, depth_dim] projected hidden states for T frames to generate
            temperature: sampling temperature (1.0 = multinomial, low -> greedy)

        Returns:
            codes: [B, T, 8] sampled codebook indices (int64)
        """
        B, T, _ = context.shape
        sampled_codes = torch.zeros(B, T, self.num_codebooks, dtype=torch.long, device=context.device)
        conditioning_sum = torch.zeros_like(context)

        # Pre-extract contiguous transposed weights to avoid non-contiguous cublasSgemm path.
        # nn.Linear stores weight as [out, in]; .t().contiguous() gives [in, out] contiguous
        # so torch.matmul(x, w_t) uses cublasGemmEx instead of the broken cublasSgemm.
        if not self.per_codebook_heads:
            mlp_w0 = self.mlp[0].weight.t().contiguous()  # [depth_dim, depth_dim]
            mlp_b0 = self.mlp[0].bias
            mlp_w2 = self.mlp[2].weight.t().contiguous()  # [depth_dim, vocab_size]
            mlp_b2 = self.mlp[2].bias

        for k in range(self.num_codebooks):
            mlp_input = context + conditioning_sum

            if self.per_codebook_heads:
                # shared_feat and cb_heads also need the contiguous fix
                sf_w = self.shared_feat[0].weight.t().contiguous()
                sf_b = self.shared_feat[0].bias
                features = torch.nn.functional.gelu(torch.matmul(mlp_input, sf_w) + sf_b)
                cb_w = self.cb_heads[k].weight.t().contiguous()
                cb_b = self.cb_heads[k].bias
                logits_k = torch.matmul(features, cb_w) + cb_b
            else:
                # Manual MLP forward: Linear -> GELU -> Linear, using contiguous weights
                h = torch.matmul(mlp_input, mlp_w0) + mlp_b0
                h = torch.nn.functional.gelu(h)
                logits_k = torch.matmul(h, mlp_w2) + mlp_b2

            # Cast to float32 — multinomial does not support bfloat16/float16
            logits_f32 = logits_k.float()
            logits_f32 = torch.nan_to_num(logits_f32, nan=0.0, posinf=1.0, neginf=-1.0)
            probs = torch.softmax(logits_f32 / max(temperature, 1e-6), dim=-1)
            flat = probs.view(B * T, self.codebook_size)
            sampled = torch.multinomial(flat, num_samples=1).view(B, T)
            sampled_codes[:, :, k] = sampled

            if k < self.num_codebooks - 1:
                cb_emb_k = self.conditioning_embeds[k](sampled)
                conditioning_sum = conditioning_sum + cb_emb_k

        return sampled_codes

    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
