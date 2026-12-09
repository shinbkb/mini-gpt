"""Decoder-only Dense GPT language model."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn

from src.inference.kv_cache import KVCache
from src.models.rmsnorm import RMSNorm
from src.models.transformer import TransformerBlock


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int = 8000
    block_size: int = 512
    rope_scaling_factor: float = 1.0
    n_layers: int = 6
    d_model: int = 384
    n_heads: int = 6
    d_ff: int = 1536
    dropout: float = 0.1
    tie_weights: bool = True
    model_type: str = "dense"
    n_experts: int = 0
    top_k: int = 2
    auxiliary_loss_coefficient: float = 0.01

    def __post_init__(self):
        if min(self.vocab_size, self.block_size, self.n_layers, self.d_model,
               self.n_heads, self.d_ff) <= 0:
            raise ValueError("model dimensions must be positive")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if (self.d_model // self.n_heads) % 2:
            raise ValueError("RoPE requires an even head dimension")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.rope_scaling_factor < 1:
            raise ValueError("rope_scaling_factor must be >= 1")
        if int(self.block_size * self.rope_scaling_factor) != self.block_size * self.rope_scaling_factor:
            raise ValueError("block_size * rope_scaling_factor must be an integer")
        if self.model_type not in {"dense", "moe"}:
            raise ValueError("model_type must be 'dense' or 'moe'")
        if self.model_type == "moe" and (self.n_experts < 2 or not 1 <= self.top_k <= self.n_experts):
            raise ValueError("MoE requires n_experts >= 2 and 1 <= top_k <= n_experts")
        if self.auxiliary_loss_coefficient < 0:
            raise ValueError("auxiliary_loss_coefficient must be nonnegative")

    @classmethod
    def from_mapping(cls, config: dict) -> "GPTConfig":
        values = {key: config[key] for key in asdict(cls()).keys() if key in config}
        if config.get("type") == "moe":
            values.setdefault("model_type", "moe")
        return cls(**values)


class GPT(nn.Module):
    """Autoregressive language model that returns logits for each input token."""
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(config.d_model, config.n_heads, config.d_ff, config.dropout,
                             n_experts=config.n_experts if config.model_type == "moe" else 0,
                             top_k=config.top_k,
                             auxiliary_loss_coefficient=config.auxiliary_loss_coefficient)
            for _ in range(config.n_layers)
        ])
        for block in self.blocks:
            block.attention.rope_scaling_factor = config.rope_scaling_factor
        self.final_norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_weights:
            self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor, *, use_cache: bool = False,
                cache: KVCache | None = None, return_aux_loss: bool = False):
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be a rank-2 torch.long tensor")
        max_context = int(self.config.block_size * self.config.rope_scaling_factor)
        if input_ids.shape[1] == 0 or input_ids.shape[1] > max_context:
            raise ValueError("input sequence length exceeds block_size * RoPE scaling factor")
        if use_cache and cache is None:
            cache = KVCache(self.config.n_layers, max_length=max_context)
        if cache is not None and len(cache) + input_ids.shape[1] > max_context:
            raise ValueError("cached sequence length exceeds block_size * RoPE scaling factor")
        position_offset = len(cache) if cache is not None else 0
        x = self.embedding_dropout(self.token_embedding(input_ids))
        auxiliary_losses = []
        for layer_idx, block in enumerate(self.blocks):
            x, auxiliary_loss = block(x, cache=cache, layer_idx=layer_idx,
                                      position_offset=position_offset)
            auxiliary_losses.append(auxiliary_loss)
        logits = self.lm_head(self.final_norm(x))
        aux_loss = torch.stack(auxiliary_losses).sum() if auxiliary_losses else logits.new_zeros(())
        if return_aux_loss:
            return logits, aux_loss
        return (logits, cache) if use_cache else logits

    def parameter_count(self) -> int:
        """Count unique trainable parameters (tied embedding/head counted once)."""
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def activated_parameter_count(self) -> int:
        """Estimate parameters used per token; top-k expert FFNs are active."""
        total = self.parameter_count()
        if self.config.model_type != "moe":
            return total
        expert_total = sum(p.numel() for block in self.blocks
                           for p in block.feed_forward.experts.parameters())
        return total - expert_total + expert_total * self.config.top_k // self.config.n_experts

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int, *,
                 temperature: float = 1.0, top_k: int | None = None,
                 eos_id: int | None = None, generator: torch.Generator | None = None,
                 use_cache: bool = True) -> torch.Tensor:
        """Sample autoregressively, optionally reusing per-layer attention K/V."""
        if max_new_tokens < 0 or temperature <= 0:
            raise ValueError("max_new_tokens must be nonnegative and temperature positive")
        if top_k is not None and not 1 <= top_k <= self.config.vocab_size:
            raise ValueError("top_k must be within vocabulary size")
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must contain a nonempty prompt batch")
        self.eval()
        max_context = int(self.config.block_size * self.config.rope_scaling_factor)
        if input_ids.shape[1] > max_context:
            raise ValueError("prompt length exceeds configured RoPE-scaled context")
        prompt_length = input_ids.shape[1]
        output = torch.empty((input_ids.shape[0], prompt_length + max_new_tokens),
                             dtype=input_ids.dtype, device=input_ids.device)
        output[:, :prompt_length].copy_(input_ids)
        output_length = prompt_length
        cache = KVCache(self.config.n_layers, max_length=max_context) if use_cache else None
        cached_length = 0
        for _ in range(max_new_tokens):
            if use_cache:
                if cached_length >= max_context:
                    # Sliding-window generation changes RoPE positions back to zero.
                    cache.clear()
                    context = output[:, output_length - max_context:output_length]
                    logits = self(context, cache=cache)[:, -1, :] / temperature
                    cached_length = output_length
                else:
                    context = output[:, cached_length:output_length]
                    logits = self(context, cache=cache)[:, -1, :] / temperature
                    cached_length = output_length
            else:
                context = output[:, max(0, output_length - max_context):output_length]
                logits = self(context)[:, -1, :] / temperature
            if top_k is not None:
                cutoff = torch.topk(logits, top_k, dim=-1).values[:, -1, None]
                logits = logits.masked_fill(logits < cutoff, float("-inf"))
            next_token = torch.multinomial(torch.softmax(logits, -1), 1, generator=generator)
            output[:, output_length:output_length + 1].copy_(next_token)
            output_length += 1
            if eos_id is not None and torch.all(next_token == eos_id):
                break
        return output[:, :output_length]
