from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from ...config import NeuralEncoderConfig
from ...layers.common.attention import MultiHeadAttention
from ...layers.common.norm import accumulation_dtype, functional_layer_norm
from ...layers.common.validation import simplex_rows


class AttentiveNeuralPooler(nn.Module):
    def __init__(self, config: NeuralEncoderConfig):
        super().__init__()
        dim = config.embed_dim
        self.num_channels = config.num_channels
        self.pool_query = nn.Parameter(torch.empty(config.pool_queries, dim))
        nn.init.normal_(self.pool_query, std=0.02)
        self.attention = MultiHeadAttention(dim, config.num_heads, config.dropout)
        self.norm = nn.LayerNorm(dim, eps=config.norm_eps)
        self.query_score = nn.Linear(dim, 1, bias=False)
        self.projection = nn.Linear(config.pool_queries * dim, dim)
        self.gate = nn.Linear(dim, dim)

    def sparse_channel_saliency(self, channel_weights: Tensor, top_k: int | None = None) -> Tensor:
        if channel_weights.ndim != 2 or channel_weights.size(1) != self.num_channels:
            raise ValueError('channel weights must have shape [B,C]')
        count = math.isqrt(self.num_channels) if top_k is None else top_k
        if type(count) is not int or not 1 <= count <= self.num_channels:
            raise ValueError('channel_top_k must be between one and the channel count')
        if not simplex_rows(channel_weights).all():
            raise ValueError('channel saliency must be finite, nonnegative and sum to one')
        probabilities = channel_weights.to(accumulation_dtype(channel_weights))
        values, indices = probabilities.topk(count, dim=-1)
        values = values / values.sum(dim=-1, keepdim=True)
        return torch.zeros_like(probabilities).scatter(-1, indices, values)

    def forward(self, tokens: Tensor, norm_params=None, *, channel_weights: Tensor | None = None,
                return_token_weights=False, return_channel_saliency=False, channel_top_k: int | None = None):
        queries = self.pool_query.unsqueeze(0).expand(tokens.size(0), -1, -1).to(tokens.dtype)
        result = self.attention(queries, tokens, tokens, return_weights=return_token_weights)
        if return_token_weights:
            responses, attention = result
        else:
            responses = result
        responses = functional_layer_norm(responses, self.norm, norm_params, 'pooler.norm')
        query_weights = self.query_score(responses).softmax(dim=1)
        summary = (query_weights * responses).sum(dim=1)
        candidate = self.projection(responses.flatten(1))
        pooled = torch.lerp(summary, candidate, self.gate(summary).sigmoid())
        diagnostics = ()
        if return_token_weights:
            token_weights = (query_weights * attention.mean(dim=1)).sum(dim=1)
            diagnostics += (token_weights,)
        if return_channel_saliency:
            if channel_weights is None or channel_weights.size(0) != tokens.size(0):
                raise ValueError('channel saliency requires topology weights for the same batch')
            diagnostics += (self.sparse_channel_saliency(channel_weights, channel_top_k),)
        return (pooled, *diagnostics) if diagnostics else pooled
