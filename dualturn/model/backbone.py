"""
QwenBackbone: Qwen2.5-0.5B with LoRA adapters.

Loads frozen Qwen base model + applies LoRA to configurable projection layers.
Accepts continuous embeddings via inputs_embeds (bypassing token embedding layer).
"""

import torch
import torch.nn as nn
from typing import List, Optional
from transformers import Qwen2ForCausalLM, Qwen2Config
from peft import LoraConfig, get_peft_model, TaskType


DEFAULT_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class QwenBackbone(nn.Module):
    """
    Qwen-0.5B backbone with LoRA adapters for audio turn-taking.

    Setup:
      - Load Qwen/Qwen2.5-0.5B base model (not instruct)
      - Apply LoRA to configurable target modules (attention + MLP)
      - Freeze all base weights, only LoRA adapters trainable
      - Accept inputs_embeds instead of input_ids

    Args:
        model_name: HuggingFace model identifier
        lora_r: LoRA rank (default: 16)
        lora_alpha: LoRA scaling factor (default: 32)
        lora_dropout: LoRA dropout (default: 0.05)
        lora_target_modules: Which layers to apply LoRA to
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B",
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        lora_target_modules: Optional[List[str]] = None,
        random_init: bool = False,
    ):
        super().__init__()

        if lora_target_modules is None:
            lora_target_modules = DEFAULT_TARGET_MODULES

        if random_init:
            print(f"Initializing {model_name} with RANDOM weights...")
            config = Qwen2Config.from_pretrained(model_name)
            self.base_model = Qwen2ForCausalLM(config)
        else:
            print(f"Loading {model_name}...")
            self.base_model = Qwen2ForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float32,
                device_map=None,
            )

        # Verify hidden size
        config = self.base_model.config
        assert config.hidden_size == 896, f"Expected hidden_size=896, got {config.hidden_size}"
        self.hidden_size = config.hidden_size

        print(f"Applying LoRA (r={lora_r}, alpha={lora_alpha}, targets={lora_target_modules})...")
        # Configure LoRA
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=lora_target_modules,
            bias="none",
        )

        # Apply LoRA
        self.model = get_peft_model(self.base_model, lora_config)
        self._merged = False

        # Print trainable parameters
        self.model.print_trainable_parameters()

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor = None,
        use_cache: bool = False,
        output_all_hidden_states: bool = False,
    ) -> torch.Tensor:
        """
        Forward pass with continuous embeddings (bypassing token embedding).

        Args:
            inputs_embeds: [B, T, 896] continuous embeddings (summed audio)
            attention_mask: [B, T] optional attention mask (default: all ones)
            use_cache: whether to return past_key_values (default: False for training)
            output_all_hidden_states: if True, return tuple of all layer hidden states

        Returns:
            hidden_states: [B, T, 896] final hidden states (or tuple of all layers)
        """
        B, T, D = inputs_embeds.shape
        assert D == self.hidden_size, f"Expected dim={self.hidden_size}, got {D}"

        # Default attention mask: attend to all positions
        if attention_mask is None:
            attention_mask = torch.ones((B, T), dtype=torch.long, device=inputs_embeds.device)

        # Forward through Qwen with inputs_embeds
        outputs = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=use_cache,
            output_hidden_states=True,
            return_dict=True,
        )

        if output_all_hidden_states:
            return outputs.hidden_states  # tuple of (num_layers+1) x [B, T, 896]

        return outputs.hidden_states[-1]  # [B, T, 896]

    def merge_lora(self):
        """Merge LoRA adapters into base weights and remove peft wrapper.

        After this call the model is a plain Qwen2ForCausalLM.
        Safe to call multiple times (no-op if already merged).
        """
        if self._merged:
            return
        self.model = self.model.merge_and_unload()
        self._merged = True

    def get_lm_head(self) -> nn.Module:
        """Returns the LM head (Linear: 896 -> vocab_size).

        Works for both peft-wrapped and merged (plain) models.
        """
        if self._merged:
            return self.model.lm_head
        return self.model.base_model.model.lm_head

    def get_embed_tokens(self) -> nn.Module:
        """Returns the token embedding table (Embedding: vocab_size -> 896).

        Used to embed separator and transcript tokens for the text branch.
        """
        if self._merged:
            return self.model.model.embed_tokens
        return self.model.base_model.model.model.embed_tokens

    def count_trainable_parameters(self) -> int:
        """Count trainable parameters (LoRA only)."""
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def count_total_parameters(self) -> int:
        """Count all parameters (base + LoRA)."""
        return sum(p.numel() for p in self.model.parameters())
