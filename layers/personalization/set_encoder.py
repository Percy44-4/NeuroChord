from __future__ import annotations

import torch
from torch import Tensor, nn

from ..common.attention import PreNormCrossAttention, PreNormSelfAttention
from ..common.validation import attention_dimensions, floating_tensor, positive_ints


def _batched(tokens: Tensor, width: int) -> Tensor:
    if tokens.ndim == 2:
        tokens = tokens.unsqueeze(0)
    floating_tensor(tokens, 'set tokens', (None, None, width))
    return tokens


class _SetFeatureDropout(nn.Dropout):
    def forward(self, values: Tensor) -> Tensor:
        if not self.training or self.p == 0:
            return values
        mask = torch.ones_like(values.narrow(-2, 0, 1))
        return values * super().forward(mask)

    def residual(self, base: Tensor, updated: Tensor) -> Tensor:
        if not self.training or self.p == 0:
            return updated
        return base + self(updated - base)


class SetAttentionBlock(nn.Module):
    def __init__(self, width: int, num_heads: int, mlp_ratio: float, dropout: float):
        super().__init__()
        attention_dimensions(width, num_heads, mlp_ratio, dropout)
        self.width = width
        self.block = PreNormSelfAttention(width, num_heads, int(width * mlp_ratio), dropout=0.0)
        self.dropout = _SetFeatureDropout(dropout)

    def forward(self, tokens: Tensor) -> Tensor:
        elements = _batched(tokens, self.width)
        encoded = self.dropout.residual(elements, self.block(elements))
        return encoded.squeeze(0) if tokens.ndim == 2 else encoded


class InducedSetAttentionBlock(nn.Module):
    def __init__(self, width: int, num_heads: int, num_inducing_points: int, mlp_ratio: float, dropout: float):
        super().__init__()
        attention_dimensions(width, num_heads, mlp_ratio, dropout)
        positive_ints(num_inducing_points=num_inducing_points)
        self.inducing_points = nn.Parameter(torch.empty(1, num_inducing_points, width))
        nn.init.normal_(self.inducing_points, std=0.02)
        hidden = int(width * mlp_ratio)
        self.to_inducing = PreNormCrossAttention(width, num_heads, hidden, dropout=0.0)
        self.to_elements = PreNormCrossAttention(width, num_heads, hidden, dropout=0.0)
        self.dropout = _SetFeatureDropout(dropout)

    def forward(self, tokens: Tensor) -> Tensor:
        elements = _batched(tokens, self.inducing_points.size(-1))
        inducing = self.inducing_points.to(elements.dtype).expand(elements.size(0), -1, -1)
        summaries = self.dropout.residual(inducing, self.to_inducing(inducing, elements))
        encoded = self.dropout.residual(elements, self.to_elements(elements, summaries))
        return encoded.squeeze(0) if tokens.ndim == 2 else encoded


class PoolingByMultiheadAttention(nn.Module):
    def __init__(self, width: int, num_heads: int, num_seeds: int, mlp_ratio: float, dropout: float):
        super().__init__()
        attention_dimensions(width, num_heads, mlp_ratio, dropout)
        positive_ints(num_seeds=num_seeds)
        self.seeds = nn.Parameter(torch.empty(1, num_seeds, width))
        nn.init.normal_(self.seeds, std=0.02)
        self.pool = PreNormCrossAttention(width, num_heads, int(width * mlp_ratio), dropout=0.0)
        self.dropout = _SetFeatureDropout(dropout)
        self.output_norm = nn.LayerNorm(width)

    def forward(self, tokens: Tensor) -> Tensor:
        elements = _batched(tokens, self.seeds.size(-1))
        queries = self.seeds.to(elements.dtype).expand(elements.size(0), -1, -1)
        pooled = self.output_norm(self.dropout.residual(queries, self.pool(queries, elements)))
        return pooled.squeeze(0) if tokens.ndim == 2 else pooled


class PermutationInvariantSetEncoder(nn.Module):
    def __init__(self, width: int, num_layers: int, num_heads: int, dropout: float,
                 use_induced: bool = False, num_inducing_points: int = 16):
        super().__init__()
        positive_ints(num_layers=num_layers)
        self.blocks = nn.Sequential(*(
            InducedSetAttentionBlock(width, num_heads, num_inducing_points, 4.0, dropout) if use_induced
            else SetAttentionBlock(width, num_heads, 4.0, dropout) for _ in range(num_layers)
        ))
        self.pool = PoolingByMultiheadAttention(width, num_heads, 1, 4.0, dropout)

    def forward(self, tokens: Tensor) -> Tensor:
        return self.pool(self.blocks(tokens)).squeeze(-2)
