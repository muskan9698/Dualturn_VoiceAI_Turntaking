"""
TurnTakingModel: Full model wrapper integrating all components.

Components:
  - DualChannelAudioEmbedding: 16 embedding tables
  - QwenBackbone: Qwen-0.5B + LoRA
  - AudioAdapter: causal transformer layer (dual-task only)
  - SequentialMLPDepthPredictor: next-codebook prediction
  - EOT heads: P(end_of_turn) — turn-final speech offset
  - HOLD heads: P(turn_hold) — within-turn pause
  - BOT heads: P(beginning_of_turn) — turn-initial speech onset
  - BC heads: P(backchannel) — listener backchannel classification
  - VAD heads: P(voice_activity) — current frame voice activity
  - FVAD head: binned future voice activity prediction

Modes:
  - "codebook": Stage 2 training (next-codebook prediction)
  - "dual_task": Stage 2 dual-task (audio codebook + ASR text via frozen LM head)
  - "shift": Stage 3 training (EOT/HOLD/BOT/BC/VAD/FVAD + auxiliary codebook)
  - "inference": Production (all probabilities)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Literal, Optional

from .embeddings import DualChannelAudioEmbedding
from .backbone import QwenBackbone
from .lstm_backbone import LSTMBackbone
from .transformer_backbone import TransformerBackbone
from .audio_adapter import AudioAdapter
from .depth_predictor import SequentialMLPDepthPredictor
from .losses import codebook_loss, focal_loss, soft_dice_loss, combined_loss, fvad_projection_loss
from .mimi_projection import DualChannelMimiProjection


class TurnTakingModel(nn.Module):
    """
    Full turn-taking model with multi-stage training support.

    Architecture:
      codes_ch0, codes_ch1 -> DualChannelAudioEmbedding -> summed [B, T, 896]
                           -> QwenBackbone (LoRA)       -> hidden [B, T, 896]
                           -> DepthPredictor (Stage 2)  -> codebook logits
                           -> ClassificationHeads        -> shift logits [B, T, 2]

    Args:
        qwen_model_name: HuggingFace model identifier (default: "Qwen/Qwen2.5-0.5B")
        lora_r: LoRA rank (default: 16)
        lora_alpha: LoRA scaling (default: 32)
        lora_dropout: LoRA dropout (default: 0.05)
        lora_target_modules: LoRA target modules (default: attn + MLP)
        depth_dim: Depth predictor dimension (default: 512)
    """

    def __init__(
        self,
        qwen_model_name: str = "Qwen/Qwen2.5-0.5B",
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        lora_target_modules: list = None,
        depth_dim: int = 512,
        num_fvad_bins: int = 4,
        probe_layer: str = None,
        backbone_type: str = "qwen",
        lstm_hidden_dim: int = 512,
        lstm_num_layers: int = 2,
        lstm_dropout: float = 0.1,
        lstm_bidirectional: bool = True,
        random_init: bool = False,
        transformer_num_layers: int = 10,
        transformer_num_heads: int = 14,
        transformer_ff_dim: int = 3584,
        transformer_dropout: float = 0.1,
        input_mode: str = "discrete",
        mimi_feat_dim: int = 512,
        use_audio_adapter: bool = False,
        audio_adapter_heads: int = 8,
        audio_adapter_ff_dim: int = 2048,
        audio_adapter_dropout: float = 0.1,
        head_type: str = "linear",
        head_hidden_dim: int = 256,
        head_dropout: float = 0.1,
        per_task_layer_attention: bool = False,
        per_codebook_heads: bool = False,
    ):
        super().__init__()
        self.num_fvad_bins = num_fvad_bins
        self.probe_layer = probe_layer
        self.backbone_type = backbone_type
        self.input_mode = input_mode
        self.use_audio_adapter = use_audio_adapter
        self.head_type = head_type
        self.per_task_layer_attention = per_task_layer_attention

        if input_mode == "continuous":
            self.mimi_projection = DualChannelMimiProjection(
                mimi_dim=mimi_feat_dim,
                hidden_dim=896,
            )
            self.audio_embeddings = None
            print(f"  Input mode: continuous (Mimi encoder features -> MLP -> 896)")
        else:
            self.audio_embeddings = DualChannelAudioEmbedding(
                num_codebooks=8,
                codebook_size=2049,
                hidden_dim=896,
            )
            self.mimi_projection = None

        if backbone_type == "lstm":
            self.backbone = LSTMBackbone(
                input_dim=896,
                hidden_dim=lstm_hidden_dim,
                num_layers=lstm_num_layers,
                dropout=lstm_dropout,
                bidirectional=lstm_bidirectional,
            )
        elif backbone_type == "transformer":
            self.backbone = TransformerBackbone(
                input_dim=896,
                num_layers=transformer_num_layers,
                num_heads=transformer_num_heads,
                ff_dim=transformer_ff_dim,
                dropout=transformer_dropout,
            )
        else:
            self.backbone = QwenBackbone(
                model_name=qwen_model_name,
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                lora_target_modules=lora_target_modules,
                random_init=random_init,
            )

        # AudioAdapter: causal transformer layer between backbone and depth predictor
        if use_audio_adapter:
            self.audio_adapter = AudioAdapter(
                hidden_dim=896,
                num_heads=audio_adapter_heads,
                ff_dim=audio_adapter_ff_dim,
                dropout=audio_adapter_dropout,
            )
            adapter_params = self.audio_adapter.count_parameters()
            print(f"  AudioAdapter enabled: {adapter_params:,} params")
        else:
            self.audio_adapter = None

        # Depth predictor for codebook prediction
        self.depth_predictor = SequentialMLPDepthPredictor(
            hidden_dim=896,
            depth_dim=depth_dim,
            num_codebooks=8,
            codebook_size=2049,
            per_codebook_heads=per_codebook_heads,
        )

        def _make_head(out_dim=1):
            if head_type == "mlp":
                return nn.Sequential(
                    nn.Linear(896, head_hidden_dim),
                    nn.GELU(),
                    nn.Dropout(head_dropout),
                    nn.Linear(head_hidden_dim, out_dim),
                )
            return nn.Linear(896, out_dim)

        # Sparse event heads (MLP when head_type="mlp")
        self.eot_head_ch0 = _make_head()
        self.eot_head_ch1 = _make_head()
        self.hold_head_ch0 = _make_head()
        self.hold_head_ch1 = _make_head()
        self.bot_head_ch0 = _make_head()
        self.bot_head_ch1 = _make_head()
        self.bc_head_ch0 = _make_head()
        self.bc_head_ch1 = _make_head()

        # Dense heads (always linear)
        self.vad_head_ch0 = nn.Linear(896, 1)
        self.vad_head_ch1 = nn.Linear(896, 1)
        self.fvad_head = nn.Linear(896, num_fvad_bins * 2)

        if head_type == "mlp":
            n_mlp_params = sum(p.numel() for h in [self.eot_head_ch0, self.hold_head_ch0,
                               self.bot_head_ch0, self.bc_head_ch0] for p in h.parameters())
            print(f"  MLP heads enabled: {n_mlp_params:,} params/4-tasks "
                  f"(hidden={head_hidden_dim}, dropout={head_dropout})")

        # Per-task learned layer attention
        if per_task_layer_attention:
            if backbone_type == "lstm":
                num_hidden_states = 1
            elif backbone_type == "transformer":
                num_hidden_states = transformer_num_layers + 1
            else:
                num_hidden_states = 25
            self._num_hidden_states = num_hidden_states
            self.task_layer_weights = nn.ParameterDict({
                task: nn.Parameter(torch.zeros(num_hidden_states))
                for task in ["eot", "hold", "bot", "bc", "vad", "fvad"]
            })
            print(f"  Per-task layer attention enabled: 6 tasks x {num_hidden_states} layers")
        else:
            self._num_hidden_states = None
            self.task_layer_weights = None

        # Learned layer weights for linear probe (ELMo-style, global -- legacy)
        if probe_layer == "weighted":
            self.layer_weights = nn.Parameter(torch.zeros(25))
            print(f"  Learned layer weights enabled: 25 scalars (softmax-normalized)")

    def _get_task_hidden(self, task_name: str, all_hidden_stack: torch.Tensor) -> torch.Tensor:
        """Get task-specific hidden states via per-task layer attention.

        Args:
            task_name: one of "eot", "hold", "bot", "bc", "vad", "fvad"
            all_hidden_stack: [num_layers, B, T, D] stacked backbone hidden states
        Returns:
            [B, T, D] weighted hidden states for this task
        """
        w = torch.softmax(self.task_layer_weights[task_name], dim=0)
        return (all_hidden_stack * w[:, None, None, None]).sum(dim=0)

    def forward(
        self,
        codes_ch0: torch.Tensor,
        codes_ch1: torch.Tensor,
        mode: Literal["codebook", "dual_task", "shift", "inference"] = "inference",
        # Context-aware targets (Stage 3)
        eot_targets: Optional[torch.Tensor] = None,
        hold_targets: Optional[torch.Tensor] = None,
        bot_targets: Optional[torch.Tensor] = None,
        bc_targets: Optional[torch.Tensor] = None,
        vad_targets: Optional[torch.Tensor] = None,
        fvad_targets: Optional[torch.Tensor] = None,
        fvad_mask: Optional[torch.Tensor] = None,
        # Weights
        weight_eot: float = 1.0,
        weight_hold: float = 1.0,
        weight_bot: float = 1.0,
        weight_bc: float = 1.0,
        weight_vad: float = 1.0,
        weight_fvad: float = 0.0,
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
        # Continuous features
        mimi_feat_ch0: Optional[torch.Tensor] = None,
        mimi_feat_ch1: Optional[torch.Tensor] = None,
        # Dual-task text args (mode="dual_task")
        **kwargs,
    ) -> dict:
        """
        Forward pass with mode-specific behavior.

        Args:
            codes_ch0: [B, T, 8] codebook indices for channel 0
            codes_ch1: [B, T, 8] codebook indices for channel 1
            mode: "codebook" (Stage 2), "shift" (Stage 3), or "inference"
            eot_targets: [B, T, 2] end-of-turn labels
            hold_targets: [B, T, 2] turn-hold labels
            bot_targets: [B, T, 2] beginning-of-turn labels
            bc_targets: [B, T, 2] backchannel labels
            mimi_feat_ch0: [B, T, 512] continuous Mimi encoder features ch0
            mimi_feat_ch1: [B, T, 512] continuous Mimi encoder features ch1
        """
        B, T, K = codes_ch0.shape

        # Dual-task mode has its own embedding + forward logic
        if mode == "dual_task":
            return self._forward_dual_task(
                codes_ch0=codes_ch0, codes_ch1=codes_ch1,
                mimi_feat_ch0=mimi_feat_ch0, mimi_feat_ch1=mimi_feat_ch1,
                text_input_ids=kwargs.get("text_input_ids"),
                text_labels=kwargs.get("text_labels"),
                text_attention_mask=kwargs.get("text_attention_mask"),
                weight_codebook=weight_codebook,
                weight_text=kwargs.get("weight_text", 1.0),
                codebook_weights=kwargs.get("codebook_weights"),
            )

        # 1. Get embeddings: discrete codebook lookup OR continuous projection
        if self.input_mode == "continuous" and mimi_feat_ch0 is not None:
            embeddings = self.mimi_projection(mimi_feat_ch0, mimi_feat_ch1)  # [B, T, 896]
        else:
            embeddings = self.audio_embeddings(codes_ch0, codes_ch1)  # [B, T, 896]

        # 2. Pass through backbone
        use_all_layers = self.per_task_layer_attention or self.probe_layer is not None
        backbone_out = self.backbone(embeddings, output_all_hidden_states=use_all_layers)

        all_hidden_stack = None
        if use_all_layers:
            all_hidden_stack = torch.stack(list(backbone_out), dim=0)  # [L, B, T, D]

        if self.probe_layer == "weighted":
            weights = torch.softmax(self.layer_weights, dim=0)
            hidden_states = (all_hidden_stack * weights[:, None, None, None]).sum(dim=0)
        elif isinstance(self.probe_layer, int):
            hidden_states = backbone_out[self.probe_layer]
        elif use_all_layers:
            hidden_states = backbone_out[-1]
        else:
            hidden_states = backbone_out  # [B, T, 896] (last layer, default)

        # 3. Mode-specific processing
        if mode == "codebook":
            # Stage 2: Codebook prediction only
            h_for_depth = self.audio_adapter(hidden_states) if self.audio_adapter is not None else hidden_states
            logits_ch0, logits_ch1 = self.depth_predictor(
                h_for_depth, codes_ch0, codes_ch1
            )  # [B, T-1, 8, 2049] each

            # Targets are next frame: codes[:, 1:, :]
            targets_ch0 = codes_ch0[:, 1:, :]
            targets_ch1 = codes_ch1[:, 1:, :]

            loss, loss_dict = combined_loss(
                codebook_logits_ch0=logits_ch0,
                codebook_logits_ch1=logits_ch1,
                codebook_targets_ch0=targets_ch0,
                codebook_targets_ch1=targets_ch1,
                weight_codebook=weight_codebook,
            )

            return {
                "loss": loss,
                "loss_dict": loss_dict,
                "logits_ch0": logits_ch0,
                "logits_ch1": logits_ch1,
            }

        elif mode == "shift":
            # Stage 3: EOT/HOLD/BOT/BC/VAD/FVAD + auxiliary codebook

            # Per-task hidden states (or shared when per_task_layer_attention=False)
            if self.per_task_layer_attention and all_hidden_stack is not None:
                h = {t: self._get_task_hidden(t, all_hidden_stack)
                     for t in ["eot", "hold", "bot", "bc", "vad", "fvad"]}
            else:
                h = {t: hidden_states for t in ["eot", "hold", "bot", "bc", "vad", "fvad"]}

            eot_logits_ch0 = self.eot_head_ch0(h["eot"]).squeeze(-1)
            eot_logits_ch1 = self.eot_head_ch1(h["eot"]).squeeze(-1)
            eot_logits = torch.stack([eot_logits_ch0, eot_logits_ch1], dim=-1)

            hold_logits_ch0 = self.hold_head_ch0(h["hold"]).squeeze(-1)
            hold_logits_ch1 = self.hold_head_ch1(h["hold"]).squeeze(-1)
            hold_logits = torch.stack([hold_logits_ch0, hold_logits_ch1], dim=-1)

            bot_logits_ch0 = self.bot_head_ch0(h["bot"]).squeeze(-1)
            bot_logits_ch1 = self.bot_head_ch1(h["bot"]).squeeze(-1)
            bot_logits = torch.stack([bot_logits_ch0, bot_logits_ch1], dim=-1)

            bc_logits_ch0 = self.bc_head_ch0(h["bc"]).squeeze(-1)
            bc_logits_ch1 = self.bc_head_ch1(h["bc"]).squeeze(-1)
            bc_logits = torch.stack([bc_logits_ch0, bc_logits_ch1], dim=-1)

            vad_logits_ch0 = self.vad_head_ch0(h["vad"]).squeeze(-1)
            vad_logits_ch1 = self.vad_head_ch1(h["vad"]).squeeze(-1)

            fvad_logits = self.fvad_head(h["fvad"])

            # Codebook prediction (auxiliary) -- through adapter if available
            h_for_depth = self.audio_adapter(hidden_states) if self.audio_adapter is not None else hidden_states
            cb_logits_ch0, cb_logits_ch1 = self.depth_predictor(
                h_for_depth, codes_ch0, codes_ch1
            )
            cb_targets_ch0 = codes_ch0[:, 1:, :]
            cb_targets_ch1 = codes_ch1[:, 1:, :]

            # Combined loss
            total_loss, loss_dict = combined_loss(
                eot_logits=eot_logits if eot_targets is not None else None,
                eot_targets=eot_targets,
                hold_logits=hold_logits if hold_targets is not None else None,
                hold_targets=hold_targets,
                bot_logits=bot_logits if bot_targets is not None else None,
                bot_targets=bot_targets,
                bc_logits=bc_logits if bc_targets is not None else None,
                bc_targets=bc_targets,
                vad_logits_ch0=vad_logits_ch0 if vad_targets is not None else None,
                vad_logits_ch1=vad_logits_ch1 if vad_targets is not None else None,
                vad_targets_ch0=vad_targets[:, :, 0] if vad_targets is not None else None,
                vad_targets_ch1=vad_targets[:, :, 1] if vad_targets is not None else None,
                fvad_logits=fvad_logits if fvad_targets is not None else None,
                fvad_targets=fvad_targets,
                fvad_mask=fvad_mask,
                codebook_logits_ch0=cb_logits_ch0,
                codebook_logits_ch1=cb_logits_ch1,
                codebook_targets_ch0=cb_targets_ch0,
                codebook_targets_ch1=cb_targets_ch1,
                weight_eot=weight_eot,
                weight_hold=weight_hold,
                weight_bot=weight_bot,
                weight_bc=weight_bc,
                weight_vad=weight_vad,
                weight_fvad=weight_fvad,
                weight_codebook=weight_codebook,
                sparse_loss_type=sparse_loss_type,
                sparse_pos_weight=sparse_pos_weight,
                bc_pos_weight=bc_pos_weight,
                eot_pos_weight=eot_pos_weight,
                hold_pos_weight=hold_pos_weight,
                bot_pos_weight=bot_pos_weight,
                eot_alpha=eot_alpha,
                hold_alpha=hold_alpha,
                bot_alpha=bot_alpha,
                bc_alpha=bc_alpha,
                focal_gamma_sparse=focal_gamma_sparse,
            )

            return {
                "loss": total_loss,
                "loss_dict": loss_dict,
                "eot_logits": eot_logits,
                "hold_logits": hold_logits,
                "bot_logits": bot_logits,
                "bc_logits": bc_logits,
                "vad_logits_ch0": vad_logits_ch0,
                "vad_logits_ch1": vad_logits_ch1,
                "fvad_logits": fvad_logits,
                "cb_logits_ch0": cb_logits_ch0,
                "cb_logits_ch1": cb_logits_ch1,
            }

        elif mode == "inference":
            if self.per_task_layer_attention and all_hidden_stack is not None:
                h = {t: self._get_task_hidden(t, all_hidden_stack)
                     for t in ["eot", "hold", "bot", "bc", "vad", "fvad"]}
            else:
                h = {t: hidden_states for t in ["eot", "hold", "bot", "bc", "vad", "fvad"]}

            eot_logits = torch.stack([
                self.eot_head_ch0(h["eot"]).squeeze(-1),
                self.eot_head_ch1(h["eot"]).squeeze(-1),
            ], dim=-1)
            hold_logits = torch.stack([
                self.hold_head_ch0(h["hold"]).squeeze(-1),
                self.hold_head_ch1(h["hold"]).squeeze(-1),
            ], dim=-1)
            bot_logits = torch.stack([
                self.bot_head_ch0(h["bot"]).squeeze(-1),
                self.bot_head_ch1(h["bot"]).squeeze(-1),
            ], dim=-1)
            bc_logits = torch.stack([
                self.bc_head_ch0(h["bc"]).squeeze(-1),
                self.bc_head_ch1(h["bc"]).squeeze(-1),
            ], dim=-1)
            vad_logits = torch.stack([
                self.vad_head_ch0(h["vad"]).squeeze(-1),
                self.vad_head_ch1(h["vad"]).squeeze(-1),
            ], dim=-1)
            fvad_logits = self.fvad_head(h["fvad"])

            return {
                "eot_probs": torch.sigmoid(eot_logits),
                "eot_logits": eot_logits,
                "hold_probs": torch.sigmoid(hold_logits),
                "hold_logits": hold_logits,
                "bot_probs": torch.sigmoid(bot_logits),
                "bot_logits": bot_logits,
                "bc_probs": torch.sigmoid(bc_logits),
                "bc_logits": bc_logits,
                "vad_probs": torch.sigmoid(vad_logits),
                "fvad_probs": torch.sigmoid(fvad_logits),
                "fvad_logits": fvad_logits,
                # backward compat aliases for VAP evaluation
                "end_probs": torch.sigmoid(eot_logits),
                "start_probs": torch.sigmoid(bot_logits),
                "shift_probs": torch.sigmoid(eot_logits),
                "shift_pred_probs": torch.sigmoid(eot_logits),
            }

        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'codebook', 'dual_task', 'shift', or 'inference'")

    def _forward_dual_task(
        self,
        codes_ch0: torch.Tensor,
        codes_ch1: torch.Tensor,
        mimi_feat_ch0: torch.Tensor,
        mimi_feat_ch1: torch.Tensor,
        text_input_ids: Optional[torch.Tensor] = None,
        text_labels: Optional[torch.Tensor] = None,
        text_attention_mask: Optional[torch.Tensor] = None,
        weight_codebook: float = 1.0,
        weight_text: float = 1.0,
        codebook_weights: Optional[torch.Tensor] = None,
        return_text_preds: bool = False,
    ) -> dict:
        """
        Stage 2 dual-task forward: audio codebook prediction + ASR text prediction.

        Audio path:  MimiProjection -> Backbone -> AudioAdapter -> DepthPredictor -> CE
        Text path:   QwenEmbedTokens -> (concatenated with audio) -> Backbone -> FrozenLMHead -> CE

        Args:
            codes_ch0/ch1: [B, T_audio, 8] discrete codes (depth predictor targets)
            mimi_feat_ch0/ch1: [B, T_audio, 512] continuous Mimi features
            text_input_ids: [B, T_text] separator + transcript + eos token IDs (None for audio-only batches)
            text_labels: [B, T_text] same as input_ids but -100 for separator/padding positions
            text_attention_mask: [B, T_text] 1 for real tokens, 0 for padding
            weight_codebook: loss weight for audio codebook prediction
            weight_text: loss weight for text prediction
        """
        assert self.mimi_projection is not None, "dual_task requires input_mode='continuous'"
        assert self.audio_adapter is not None, "dual_task requires use_audio_adapter=True"

        B = codes_ch0.shape[0]
        T_audio = codes_ch0.shape[1]

        audio_embeds = self.mimi_projection(mimi_feat_ch0, mimi_feat_ch1)  # [B, T_audio, 896]

        if text_input_ids is not None:
            embed_tokens = self.backbone.get_embed_tokens()
            text_embeds = embed_tokens(text_input_ids)  # [B, T_text, 896]
            full_input = torch.cat([audio_embeds, text_embeds], dim=1)  # [B, T_total, 896]

            audio_mask = torch.ones(B, T_audio, dtype=torch.long, device=audio_embeds.device)
            full_mask = torch.cat([audio_mask, text_attention_mask], dim=1)
        else:
            full_input = audio_embeds
            full_mask = None

        hidden = self.backbone(full_input, attention_mask=full_mask)  # [B, T_total, 896]

        # --- Audio branch ---
        h_audio = hidden[:, :T_audio, :]
        h_adapted = self.audio_adapter(h_audio)
        logits_ch0, logits_ch1 = self.depth_predictor(h_adapted, codes_ch0, codes_ch1)

        targets_ch0 = codes_ch0[:, 1:, :]
        targets_ch1 = codes_ch1[:, 1:, :]
        audio_loss = codebook_loss(logits_ch0, logits_ch1, targets_ch0, targets_ch1, codebook_weights)

        loss_dict = {
            "loss_audio": audio_loss.item(),
            "audio_ppl": torch.exp(audio_loss / 2).item(),
        }
        total_loss = weight_codebook * audio_loss

        # --- Text branch (SWB batches only) ---
        text_loss = None
        if text_input_ids is not None and text_labels is not None:
            h_text = hidden[:, T_audio:, :]  # [B, T_text, 896]
            lm_head = self.backbone.get_lm_head()
            text_logits = lm_head(h_text)  # [B, T_text, vocab_size]

            shift_logits = text_logits[:, :-1, :].contiguous()
            shift_labels = text_labels[:, 1:].contiguous()

            text_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            total_loss = total_loss + weight_text * text_loss

            with torch.no_grad():
                valid_mask = shift_labels != -100
                if valid_mask.any():
                    preds = shift_logits.argmax(dim=-1)
                    correct = (preds == shift_labels) & valid_mask
                    token_acc = correct.sum().float() / valid_mask.sum().float()
                else:
                    token_acc = torch.tensor(0.0)

            loss_dict["loss_text"] = text_loss.item()
            loss_dict["text_ppl"] = torch.exp(text_loss).item()
            loss_dict["text_token_acc"] = token_acc.item()

        loss_dict["loss_total"] = total_loss.item()

        result = {
            "loss": total_loss,
            "loss_dict": loss_dict,
            "logits_ch0": logits_ch0,
            "logits_ch1": logits_ch1,
        }
        if return_text_preds and text_input_ids is not None and text_labels is not None:
            with torch.no_grad():
                result["text_preds"] = shift_logits.argmax(dim=-1)
                result["text_labels_shifted"] = shift_labels
        return result

    def _classification_heads(self):
        """Yield all classification head modules."""
        for head in [
            self.eot_head_ch0, self.eot_head_ch1,
            self.hold_head_ch0, self.hold_head_ch1,
            self.bot_head_ch0, self.bot_head_ch1,
            self.bc_head_ch0, self.bc_head_ch1,
            self.vad_head_ch0, self.vad_head_ch1,
            self.fvad_head,
        ]:
            yield head

    def _set_heads_grad(self, requires_grad: bool):
        """Set requires_grad for all classification heads and task layer weights."""
        for head in self._classification_heads():
            for param in head.parameters():
                param.requires_grad = requires_grad
        if self.task_layer_weights is not None:
            for param in self.task_layer_weights.values():
                param.requires_grad = requires_grad

    def freeze_for_stage(self, stage: Literal["stage2", "stage3", "stage2_dual_task", "stage2_dual_task_ft", "linear_probe", "full_finetune", "lstm_baseline"]):
        """Freeze/unfreeze components for specific training stage."""
        if stage == "stage2":
            if self.audio_embeddings is not None:
                for param in self.audio_embeddings.parameters():
                    param.requires_grad = True
            if self.mimi_projection is not None:
                for param in self.mimi_projection.parameters():
                    param.requires_grad = True
            if self.audio_adapter is not None:
                for param in self.audio_adapter.parameters():
                    param.requires_grad = True
            for param in self.depth_predictor.parameters():
                param.requires_grad = True
            self._set_heads_grad(False)
            print("[OK] Configured for Stage 2: audio_emb/mimi_proj + LoRA + adapter + depth_predictor trainable")

        elif stage == "stage2_dual_task":
            assert self.mimi_projection is not None, "dual_task requires continuous input mode"
            assert self.audio_adapter is not None, "dual_task requires audio adapter"
            for param in self.mimi_projection.parameters():
                param.requires_grad = True
            for param in self.audio_adapter.parameters():
                param.requires_grad = True
            for param in self.depth_predictor.parameters():
                param.requires_grad = True
            self._set_heads_grad(False)
            print("[OK] Configured for Stage 2 Dual-Task: mimi_proj + LoRA + adapter + depth trainable, LM head frozen")

        elif stage == "stage2_dual_task_ft":
            assert self.mimi_projection is not None, "dual_task requires continuous input mode"
            assert self.audio_adapter is not None, "dual_task requires audio adapter"
            self.backbone.merge_lora()
            for param in self.backbone.model.parameters():
                param.requires_grad = True
            for param in self.mimi_projection.parameters():
                param.requires_grad = True
            for param in self.audio_adapter.parameters():
                param.requires_grad = True
            for param in self.depth_predictor.parameters():
                param.requires_grad = True
            self._set_heads_grad(False)
            total = sum(p.numel() for p in self.parameters() if p.requires_grad)
            print(f"[OK] Configured for Stage 2 Dual-Task FULL FINETUNE: ALL {total:,} params trainable (LoRA merged, LM head trainable)")

        elif stage == "stage3":
            if self.audio_embeddings is not None:
                for param in self.audio_embeddings.parameters():
                    param.requires_grad = True
            if self.mimi_projection is not None:
                for param in self.mimi_projection.parameters():
                    param.requires_grad = True
            if self.audio_adapter is not None:
                for param in self.audio_adapter.parameters():
                    param.requires_grad = True
            for param in self.depth_predictor.parameters():
                param.requires_grad = True
            self._set_heads_grad(True)
            print("[OK] Configured for Stage 3: all components trainable (except Qwen base)")

        elif stage == "linear_probe":
            if self.audio_embeddings is not None:
                for param in self.audio_embeddings.parameters():
                    param.requires_grad = False
            if self.mimi_projection is not None:
                for param in self.mimi_projection.parameters():
                    param.requires_grad = False
            if self.audio_adapter is not None:
                for param in self.audio_adapter.parameters():
                    param.requires_grad = False
            for param in self.backbone.model.parameters():
                param.requires_grad = False
            for param in self.depth_predictor.parameters():
                param.requires_grad = True
            self._set_heads_grad(True)
            extra = ""
            if hasattr(self, 'layer_weights'):
                self.layer_weights.requires_grad = True
                extra = " + learned layer weights"
            if self.task_layer_weights is not None:
                extra += " + per-task layer attention"
            print(f"[OK] Configured for Linear Probe: all heads{extra} trainable (backbone frozen)")

        elif stage == "full_finetune":
            if hasattr(self.backbone.model, "merge_and_unload"):
                self.backbone.model = self.backbone.model.merge_and_unload()
                self.backbone._merged = True
            for param in self.backbone.model.parameters():
                param.requires_grad = True
            if self.audio_embeddings is not None:
                for param in self.audio_embeddings.parameters():
                    param.requires_grad = True
            if self.mimi_projection is not None:
                for param in self.mimi_projection.parameters():
                    param.requires_grad = True
            for param in self.depth_predictor.parameters():
                param.requires_grad = True
            self._set_heads_grad(True)
            total = sum(p.numel() for p in self.parameters() if p.requires_grad)
            print(f"[OK] Configured for Full Fine-tune: ALL {total:,} params trainable (LoRA merged into base)")

        elif stage == "lstm_baseline":
            for param in self.parameters():
                param.requires_grad = True
            total = sum(p.numel() for p in self.parameters() if p.requires_grad)
            print(f"[OK] Configured for LSTM Baseline: ALL {total:,} params trainable")

        else:
            raise ValueError(f"Unknown stage: {stage}.")

    def count_trainable_parameters(self) -> dict:
        """Count trainable parameters by component."""
        emb_count = 0
        if self.audio_embeddings is not None:
            emb_count = sum(p.numel() for p in self.audio_embeddings.parameters() if p.requires_grad)
        proj_count = 0
        if self.mimi_projection is not None:
            proj_count = sum(p.numel() for p in self.mimi_projection.parameters() if p.requires_grad)
        adapter_count = 0
        if self.audio_adapter is not None:
            adapter_count = sum(p.numel() for p in self.audio_adapter.parameters() if p.requires_grad)

        head_params = sum(
            sum(p.numel() for p in head.parameters() if p.requires_grad)
            for head in self._classification_heads()
        )

        counts = {
            "audio_embeddings": emb_count,
            "mimi_projection": proj_count,
            "audio_adapter": adapter_count,
            "backbone_lora": self.backbone.count_trainable_parameters(),
            "depth_predictor": sum(p.numel() for p in self.depth_predictor.parameters() if p.requires_grad),
            "classification_heads": head_params,
        }
        counts["total"] = sum(counts.values())
        return counts
