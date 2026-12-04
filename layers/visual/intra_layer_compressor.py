from __future__ import annotations

import torch
from torch import Tensor, nn

from ..common.attention import MultiHeadAttention
from ..common.mlp import FeedForward
from ..common.norm import accumulation_dtype
from ..common.validation import attention_dimensions, finite_numbers, floating_tensor, positive_ints


def _distribution_entropy(weights: Tensor) -> Tensor:
    probs = weights.to(accumulation_dtype(weights))
    log_probs = probs.clamp_min(torch.finfo(probs.dtype).tiny).log()
    return -(probs * log_probs).sum(dim=-1)


def compression_entropy(weights: Tensor) -> Tensor:
    floating_tensor(weights, 'spatial compression weights', (None, None, None, None))
    return _distribution_entropy(weights).mean(dim=(1, 2))


class CrossAttentionBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float, dropout: float, norm_eps: float):
        super().__init__()
        attention_dimensions(embed_dim, num_heads, mlp_ratio, dropout)
        finite_numbers(0, False, norm_eps=norm_eps)
        self.attention = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.attention_norm = nn.LayerNorm(embed_dim, eps=norm_eps)
        self.ffn = FeedForward(embed_dim, int(embed_dim * mlp_ratio), dropout)
        self.ffn_norm = nn.LayerNorm(embed_dim, eps=norm_eps)

    def forward(self, queries: Tensor, memory: Tensor, *, return_weights: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        update = self.attention(queries, memory, memory, return_weights=return_weights)
        if return_weights:
            update, weights = update
        tokens = self.attention_norm(queries + update)
        tokens = self.ffn_norm(tokens + self.ffn(tokens))
        return (tokens, weights) if return_weights else tokens


class IntraLayerCompressor(nn.Module):
    compression_entropy = staticmethod(compression_entropy)

    def __init__(self, embed_dim: int, summary_tokens_per_layer: int, num_heads: int,
                 mlp_ratio: float, dropout: float, norm_eps: float):
        super().__init__()
        positive_ints(summary_tokens_per_layer=summary_tokens_per_layer)
        self.block = CrossAttentionBlock(embed_dim, num_heads, mlp_ratio, dropout, norm_eps)
        self.compress_queries = nn.Parameter(torch.empty(summary_tokens_per_layer, embed_dim))
        nn.init.normal_(self.compress_queries, std=0.02)

    def forward(self, tokens: Tensor, *, return_weights: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        floating_tensor(tokens, 'single-layer patch tokens', (None, None, self.compress_queries.size(1)))
        queries = self.compress_queries.to(dtype=tokens.dtype).unsqueeze(0).expand(tokens.size(0), -1, -1)
        return self.block(queries, tokens, return_weights=return_weights)
