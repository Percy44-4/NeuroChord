from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .drop_path import DropPath
from .mlp import ResidualMLP
from .norm import RMSNorm, accumulation_dtype
from .validation import attention_dimensions, compatible_tensors, floating_tensor, padding_mask


class MultiHeadAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0, qk_norm: bool = False,
                 norm_eps: float = 1e-5):
        super().__init__()
        attention_dimensions(dim, num_heads, 1.0, dropout)
        self.width = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.q_norm = RMSNorm(self.head_dim, norm_eps) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim, norm_eps) if qk_norm else nn.Identity()
        self.attention_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)

    def _heads(self, x: Tensor) -> Tensor:
        return x.reshape(x.size(0), x.size(1), self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self, query: Tensor, key: Tensor | None = None, value: Tensor | None = None, *,
        key_padding_mask: Tensor | None = None, causal: bool = False, return_weights: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        key = query if key is None else key
        value = key if value is None else value
        floating_tensor(query, 'query', (None, None, self.width))
        floating_tensor(key, 'key', (query.size(0), None, self.width))
        floating_tensor(value, 'value', key.shape)
        compatible_tensors(query, key, value)
        q = self.q_norm(self._heads(self.q_proj(query)))
        k = self.k_norm(self._heads(self.k_proj(key)))
        v = self._heads(self.v_proj(value))
        allowed = None
        if key_padding_mask is not None:
            padding_mask(key_padding_mask, key.size(0), key.size(1), key.device)
            allowed = ~key_padding_mask[:, None, None, :]
        if causal:
            triangle = torch.ones((query.size(1), key.size(1)), dtype=torch.bool, device=q.device).tril_()
            allowed = triangle if allowed is None else allowed & triangle
        if return_weights:
            with torch.autocast(device_type=q.device.type, enabled=False):
                q_math, k_math = q.to(accumulation_dtype(q)), k.to(accumulation_dtype(k))
                logits = (q_math * self.head_dim ** -0.5) @ k_math.transpose(-2, -1)
                if allowed is not None:
                    logits = logits.masked_fill(~allowed, torch.finfo(logits.dtype).min)
                weights = logits.softmax(-1)
                if allowed is not None:
                    weights = weights.masked_fill(~allowed, 0)
                context = (self.attention_dropout(weights) @ v.to(weights.dtype)).to(v.dtype)
        else:
            context = F.scaled_dot_product_attention(
                q, k, v, attn_mask=allowed,
                dropout_p=self.attention_dropout.p if self.training else 0.0,
            )
        mixed = context.transpose(1, 2).reshape_as(query)
        output = self.output_dropout(self.out_proj(mixed))
        if allowed is not None:
            output = output.masked_fill(~allowed.any(-1).reshape(-1, allowed.size(-2), 1), 0.0)
        return (output, weights) if return_weights else output


class PreNormSelfAttention(nn.Module):
    def __init__(self, width: int, num_heads: int, hidden_dim: int, dropout: float = 0.0,
                 drop_path: float = 0.0, eps: float = 1e-5):
        super().__init__()
        self.norm = nn.LayerNorm(width, eps=eps)
        self.attention = MultiHeadAttention(width, num_heads, dropout)
        self.residual = DropPath(drop_path)
        self.ffn = ResidualMLP(width, hidden_dim, dropout, drop_path, eps)

    def forward(self, tokens: Tensor, key_padding_mask: Tensor | None = None, causal: bool = False) -> Tensor:
        delta = self.attention(self.norm(tokens), key_padding_mask=key_padding_mask, causal=causal)
        return self.ffn(tokens + self.residual(delta))


class PreNormCrossAttention(nn.Module):
    def __init__(self, width: int, num_heads: int, hidden_dim: int, dropout: float = 0.0, eps: float = 1e-5):
        super().__init__()
        self.query_norm = nn.LayerNorm(width, eps=eps)
        self.memory_norm = nn.LayerNorm(width, eps=eps)
        self.attention = MultiHeadAttention(width, num_heads, dropout)
        self.ffn = ResidualMLP(width, hidden_dim, dropout, eps=eps)

    def forward(self, queries: Tensor, memory: Tensor, key_padding_mask: Tensor | None = None) -> Tensor:
        keys = self.memory_norm(memory)
        query = self.query_norm(queries).to(dtype=keys.dtype)
        update = self.attention(query, keys, key_padding_mask=key_padding_mask)
        return self.ffn(queries + update)
