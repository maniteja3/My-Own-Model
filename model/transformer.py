"""A small decoder-only Transformer language model implemented in PyTorch."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class TransformerConfig:
    vocab_size: int
    block_size: int = 128
    n_embd: int = 64
    n_head: int = 4
    n_layer: int = 2
    ff_multiplier: int = 4
    dropout: float = 0.1
    bias: bool = True
    efficient_attention: bool = True
    tie_embeddings: bool = False

    def __post_init__(self) -> None:
        if self.vocab_size < 1:
            raise ValueError("vocab_size must be at least 1.")
        if self.block_size < 1:
            raise ValueError("block_size must be at least 1.")
        if self.n_embd < 1 or self.n_head < 1:
            raise ValueError("n_embd and n_head must be at least 1.")
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head.")
        if self.n_layer < 1:
            raise ValueError("n_layer must be at least 1.")
        if self.ff_multiplier < 1:
            raise ValueError("ff_multiplier must be at least 1.")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be at least 0 and less than 1.")

    @classmethod
    def from_json(cls, path: Path) -> TransformerConfig:
        config_data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(config_data, dict):
            raise ValueError("Model configuration must be a JSON object.")
        return cls(**config_data)


class CausalSelfAttention(nn.Module):
    """One self-attention head that masks every future position."""

    def __init__(self, config: TransformerConfig, head_dim: int) -> None:
        super().__init__()
        self.key = nn.Linear(config.n_embd, head_dim, bias=config.bias)
        self.query = nn.Linear(config.n_embd, head_dim, bias=config.bias)
        self.value = nn.Linear(config.n_embd, head_dim, bias=config.bias)
        self.attention_dropout = nn.Dropout(config.dropout)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool)),
            persistent=False,
        )
        self.head_dim = head_dim
        self.efficient_attention = config.efficient_attention

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        _, sequence_length, _ = inputs.shape
        if sequence_length > self.causal_mask.size(0):
            raise ValueError(
                f"Sequence length {sequence_length} exceeds the configured "
                f"block size {self.causal_mask.size(0)}."
            )

        keys = self.key(inputs)
        queries = self.query(inputs)
        values = self.value(inputs)

        if self.efficient_attention and hasattr(
            F,
            "scaled_dot_product_attention",
        ):
            attended = F.scaled_dot_product_attention(
                queries.unsqueeze(1),
                keys.unsqueeze(1),
                values.unsqueeze(1),
                dropout_p=(
                    self.attention_dropout.p if self.training else 0.0
                ),
                is_causal=True,
            )
            return attended.squeeze(1)

        scores = queries @ keys.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)
        allowed_positions = self.causal_mask[:sequence_length, :sequence_length]
        scores = scores.masked_fill(~allowed_positions, torch.finfo(scores.dtype).min)
        weights = F.softmax(scores, dim=-1)
        weights = self.attention_dropout(weights)
        return weights @ values


class MultiHeadAttention(nn.Module):
    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        head_dim = config.n_embd // config.n_head
        self.heads = nn.ModuleList(
            CausalSelfAttention(config, head_dim) for _ in range(config.n_head)
        )
        self.projection = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.residual_dropout = nn.Dropout(config.dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        head_outputs = [head(inputs) for head in self.heads]
        combined = torch.cat(head_outputs, dim=-1)
        return self.residual_dropout(self.projection(combined))


class FeedForward(nn.Module):
    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        hidden_size = config.ff_multiplier * config.n_embd
        self.layers = nn.Sequential(
            nn.Linear(config.n_embd, hidden_size, bias=config.bias),
            nn.GELU(),
            nn.Linear(hidden_size, config.n_embd, bias=config.bias),
            nn.Dropout(config.dropout),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


class TransformerBlock(nn.Module):
    """Pre-layer-normalized attention and feed-forward residual block."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.n_embd)
        self.attention = MultiHeadAttention(config)
        self.feed_forward_norm = nn.LayerNorm(config.n_embd)
        self.feed_forward = FeedForward(config)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = inputs + self.attention(self.attention_norm(inputs))
        return hidden + self.feed_forward(self.feed_forward_norm(hidden))


class TransformerLanguageModel(nn.Module):
    """Decoder-only Transformer with next-token logits at every position."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.Sequential(
            *(TransformerBlock(config) for _ in range(config.n_layer))
        )
        self.final_norm = nn.LayerNorm(config.n_embd)
        self.language_model_head = nn.Linear(
            config.n_embd,
            config.vocab_size,
            bias=False,
        )
        if config.tie_embeddings:
            self.language_model_head.weight = self.token_embedding.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence].")
        if input_ids.dtype != torch.long:
            raise ValueError("input_ids must use torch.long token IDs.")
        batch_size, sequence_length = input_ids.shape
        if sequence_length < 1:
            raise ValueError("input_ids must contain at least one token.")
        if sequence_length > self.config.block_size:
            raise ValueError(
                f"Sequence length {sequence_length} exceeds block size "
                f"{self.config.block_size}."
            )
        if targets is not None:
            if targets.shape != input_ids.shape:
                raise ValueError("targets must have the same shape as input_ids.")
            if targets.dtype != torch.long:
                raise ValueError("targets must use torch.long token IDs.")

        positions = torch.arange(sequence_length, device=input_ids.device)
        token_vectors = self.token_embedding(input_ids)
        position_vectors = self.position_embedding(positions)
        hidden = self.embedding_dropout(token_vectors + position_vectors)
        hidden = self.blocks(hidden)
        logits = self.language_model_head(self.final_norm(hidden))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(batch_size * sequence_length, self.config.vocab_size),
                targets.reshape(batch_size * sequence_length),
            )
        return logits, loss

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        if input_ids.ndim != 2 or input_ids.size(1) < 1:
            raise ValueError("input_ids must have shape [batch, non-empty sequence].")
        if input_ids.dtype != torch.long:
            raise ValueError("input_ids must use torch.long token IDs.")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative.")
        if temperature <= 0:
            raise ValueError("temperature must be greater than 0.")
        if top_k is not None and not 1 <= top_k <= self.config.vocab_size:
            raise ValueError("top_k must be between 1 and vocab_size.")

        was_training = self.training
        self.eval()
        try:
            generated = input_ids
            for _ in range(max_new_tokens):
                context = generated[:, -self.config.block_size :]
                logits, _ = self(context)
                next_token_logits = logits[:, -1, :] / temperature
                if top_k is not None:
                    top_values, _ = torch.topk(next_token_logits, top_k)
                    threshold = top_values[:, -1].unsqueeze(-1)
                    next_token_logits = next_token_logits.masked_fill(
                        next_token_logits < threshold,
                        torch.finfo(next_token_logits.dtype).min,
                    )
                probabilities = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1)
                generated = torch.cat((generated, next_token), dim=1)
            return generated
        finally:
            self.train(was_training)
