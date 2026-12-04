from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...config import NeuralEncoderConfig
from ...layers.common.drop_path import DropPath
from ...layers.common.norm import functional_layer_norm
from ..adapters.linear import AdaptedLinear
from ..adapters.mixture import AdapterBasisMixture


class RotaryTemporalEmbedding(nn.Module):
    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        self.pairs = head_dim // 2
        if head_dim < 1 or base <= 0:
            raise ValueError('rotary dimension and frequency base must be positive')
        frequencies = base ** (-2 * torch.arange(self.pairs, dtype=torch.float32) / head_dim)
        self.register_buffer('inv_freq', frequencies, persistent=False)

    def forward(self, query: Tensor, key: Tensor) -> tuple[Tensor, Tensor]:
        if query.shape != key.shape or query.size(-1) != self.head_dim:
            raise ValueError('rotary query and key must have matching temporal and head dimensions')
        if not self.pairs:
            return query, key
        dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
        positions = torch.arange(query.size(-2), device=query.device, dtype=dtype)
        angles = positions[:, None] * self.inv_freq.to(dtype)
        cos, sin = angles.cos().to(query.dtype), angles.sin().to(query.dtype)

        def rotate(x):
            width = 2 * self.pairs
            even, odd = x[..., :width:2], x[..., 1:width:2]
            pairs = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
            return torch.cat((pairs.flatten(-2), x[..., width:]), dim=-1)

        return rotate(query), rotate(key)


class NeuralTransformerBlock(nn.Module):
    projection_names = ('q_proj', 'k_proj', 'v_proj', 'out_proj', 'fc1', 'fc2')

    def __init__(self, config: NeuralEncoderConfig, index: int, norm_prefix: str | None = None):
        super().__init__()
        self.norm_prefix = f'blocks.{index}' if norm_prefix is None else norm_prefix
        dim = config.embed_dim
        self.num_heads = config.num_heads
        self.head_dim = dim // self.num_heads
        if dim % self.num_heads:
            raise ValueError('num_heads must divide embed_dim')
        self.norm1 = nn.LayerNorm(dim, eps=config.norm_eps)
        self.norm2 = nn.LayerNorm(dim, eps=config.norm_eps)

        def linear(inputs, outputs):
            return AdaptedLinear(inputs, outputs, config.adapter_num_bases, config.adapter_rank,
                                 config.adapter_scale, enable_adapter=index in config.adapter_layer_indices)

        self.q_proj = linear(dim, dim)
        self.k_proj = linear(dim, dim)
        self.v_proj = linear(dim, dim)
        self.out_proj = linear(dim, dim)
        hidden = int(dim * config.mlp_ratio)
        self.fc1 = linear(dim, hidden)
        self.fc2 = linear(hidden, dim)
        self.rotary = RotaryTemporalEmbedding(self.head_dim) if config.use_rotary_pos_emb else None
        self.dropout = nn.Dropout(config.dropout)
        self.drop_path = DropPath(config.drop_path_rate * index / max(1, config.num_layers - 1))

    @property
    def has_adapters(self) -> bool:
        return self.q_proj.adapter is not None

    def adapter_sites(self):
        return {f'{self.norm_prefix}.{name}': getattr(self, name) for name in self.projection_names
                if self.has_adapters}

    def adapter_frobenius_norm_sq(self, adapter_weights):
        return AdapterBasisMixture.total_frobenius_norm_sq(self.adapter_sites(), adapter_weights)

    def forward(self, tokens: Tensor, adapter_weights=None, norm_params=None) -> Tensor:
        if not self.has_adapters:
            adapter_weights = None
        elif isinstance(adapter_weights, Tensor) and adapter_weights.ndim == 3:
            adapter_weights = AdapterBasisMixture.by_site(adapter_weights, self.adapter_sites())

        def project(name, x):
            weights = (adapter_weights[f'{self.norm_prefix}.{name}'] if isinstance(adapter_weights, Mapping)
                       else adapter_weights)
            return getattr(self, name)(x, weights)

        x = functional_layer_norm(tokens, self.norm1, norm_params, f'{self.norm_prefix}.norm1')
        batch, length, width = x.shape

        def heads(name):
            return project(name, x).reshape(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

        q, k, v = heads('q_proj'), heads('k_proj'), heads('v_proj')
        if self.rotary is not None:
            q, k = self.rotary(q, k)
        context = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout.p if self.training else 0.0)
        attended = context.transpose(1, 2).reshape(batch, length, width)
        tokens = tokens + self.drop_path(self.dropout(project('out_proj', attended)))
        x = functional_layer_norm(tokens, self.norm2, norm_params, f'{self.norm_prefix}.norm2')
        hidden = self.dropout(F.gelu(project('fc1', x)))
        return tokens + self.drop_path(self.dropout(project('fc2', hidden)))


class NeuralTransformerStack(nn.ModuleList):
    def __init__(self, config: NeuralEncoderConfig):
        super().__init__(NeuralTransformerBlock(config, i) for i in range(config.num_layers))
        self.site_names = tuple(self.adapter_sites())

    @property
    def has_adapters(self) -> bool:
        return bool(self.site_names)

    def adapter_sites(self):
        return {name: projection for block in self for name, projection in block.adapter_sites().items()}

    def adapter_frobenius_norm_sq(self, adapter_weights):
        return AdapterBasisMixture.total_frobenius_norm_sq(self.adapter_sites(), adapter_weights)

    def forward(self, tokens: Tensor, adapter_weights=None, norm_params=None) -> Tensor:
        weights = AdapterBasisMixture.by_site(adapter_weights, self.site_names)
        for block in self:
            tokens = block(tokens, weights, norm_params)
        return tokens
