from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ...config import VisualMemoryConfig
from ...heads.projections import ModalProjectionHead
from ...structures import VisualMemoryBank, VisualReadoutOutput
from ..common.norm import accumulation_dtype
from ..common.validation import floating_tensor, simplex_rows
from .hierarchical_memory import _layer_positions
from .intra_layer_compressor import CrossAttentionBlock, _distribution_entropy
from .position_encoding import SpatialLayerPositionEncoder


@dataclass(frozen=True)
class VisualSpatialAttribution:
    selected_layers: tuple[int, ...]
    head_query_layer_weights: Tensor
    query_spatial_weights: tuple[Tensor, ...]

    @property
    def query_layer_weights(self) -> Tensor:
        return self.head_query_layer_weights.mean(dim=1)

    @property
    def head_layer_weights(self) -> Tensor:
        return self.head_query_layer_weights.mean(dim=2)

    @property
    def layer_weights(self) -> Tensor:
        return self.head_query_layer_weights.mean(dim=(1, 2))

    @property
    def spatial_weights(self) -> tuple[Tensor, ...]:
        return tuple(weights.mean(dim=1) for weights in self.query_spatial_weights)

    @property
    def query_layer_entropy(self) -> Tensor:
        return _distribution_entropy(self.query_layer_weights)

    @property
    def head_layer_entropy(self) -> Tensor:
        return _distribution_entropy(self.head_layer_weights)

    @property
    def head_query_layer_entropy(self) -> Tensor:
        return _distribution_entropy(self.head_query_layer_weights)


def _layer_masses(attention: Tensor, count: int, size: int) -> Tensor:
    return attention.unflatten(-1, (count, size)).sum(dim=-1)


def compose_spatial_attribution(query_attention: Tensor, bank: VisualMemoryBank, *,
                                active_layer_indices: Sequence[int] | None = None,
                                spatial_shapes: Sequence[tuple[int, int]] | None = None) -> VisualSpatialAttribution:
    selected = bank.selected_layers if active_layer_indices is None else tuple(active_layer_indices)
    positions = _layer_positions(bank.selected_layers, selected)
    maps = bank.spatial_compression_weights
    if maps is None:
        raise ValueError('spatial attribution requires a bank built with return_weights=True')
    if len(maps) != len(bank.selected_layers):
        raise ValueError('expected one compression map per bank layer')
    if spatial_shapes is not None and len(spatial_shapes) != len(maps):
        raise ValueError('supply grids in bank layer order, including inactive layers')

    batch = bank.memory.size(0)
    size = bank.summary_tokens_per_layer
    floating_tensor(bank.memory, 'bank memory', (batch, len(maps) * size, None))
    floating_tensor(query_attention, 'query attention', (batch, None, None, len(selected) * size))
    if query_attention.device != bank.memory.device:
        raise ValueError('query attention and bank must share a device')
    for index, weights in enumerate(maps):
        floating_tensor(weights, 'compression map', (batch, None, size, None))
        if weights.device != bank.memory.device:
            raise ValueError('compression maps and bank must share a device')
        if spatial_shapes is not None:
            SpatialLayerPositionEncoder.grid_shape(weights.size(-1), spatial_shapes[index])

    if not simplex_rows(query_attention).all():
        raise ValueError('expected pre-dropout query probabilities over the requested layers')
    dtype = accumulation_dtype(query_attention)
    for index in positions:
        dtype = torch.promote_types(dtype, accumulation_dtype(maps[index]))
    spatial = []
    with torch.autocast(device_type=query_attention.device.type, enabled=False):
        attention = query_attention.to(dtype)
        masses = _layer_masses(attention, len(selected), size)
        per_query = attention.mean(dim=1).unflatten(-1, (len(selected), size))
        for packed, source in enumerate(positions):
            weights = maps[source]
            if not simplex_rows(weights).all():
                raise ValueError('expected pre-dropout patch probabilities for each summary token')
            summary_to_patch = weights.mean(dim=1, dtype=dtype)
            patch_mass = torch.bmm(per_query.select(2, packed), summary_to_patch)
            if spatial_shapes is not None:
                patch_mass = patch_mass.unflatten(-1, spatial_shapes[source])
            spatial.append(patch_mass)
    return VisualSpatialAttribution(selected, masses, tuple(spatial))


class VisualQueryReadout(nn.Module):
    def __init__(self, config: VisualMemoryConfig):
        super().__init__()
        self.selected_layers = config.selected_layers
        self.summary_tokens_per_layer = config.summary_tokens_per_layer if config.use_hierarchical_memory else 1
        self.memory_length = len(self.selected_layers) * self.summary_tokens_per_layer
        dim = config.embed_dim
        self.shared_queries = nn.Parameter(torch.empty(config.num_readout_queries, dim))
        nn.init.normal_(self.shared_queries, std=0.02)
        self.blocks = nn.ModuleList(CrossAttentionBlock(dim, config.num_heads, config.mlp_ratio,
                                                       config.dropout, config.norm_eps)
                                    for _ in range(config.readout_layers))
        self.projection = ModalProjectionHead(dim, dim, dim, config.dropout, eps=config.norm_eps)

    def clone_shared_queries(self) -> Tensor:
        return self.shared_queries.detach().clone()

    def _select_memory(self, memory: Tensor | VisualMemoryBank,
                       active_layer_indices: Sequence[int] | None) -> tuple[Tensor, int]:
        if isinstance(memory, VisualMemoryBank):
            available = memory.selected_layers
            _layer_positions(self.selected_layers, available)
            size = memory.summary_tokens_per_layer
            tokens = memory.memory
        else:
            available = self.selected_layers
            size = self.summary_tokens_per_layer
            tokens = memory
        floating_tensor(tokens, 'visual memory', (None, None, self.shared_queries.size(1)))
        count, remainder = divmod(tokens.size(1), size)
        if remainder or count > len(available):
            raise ValueError('memory must contain whole blocks of layer summaries')
        if active_layer_indices is not None:
            positions = _layer_positions(available, active_layer_indices)
            if count == len(available):
                if positions != tuple(range(count)):
                    blocks = tokens.unflatten(1, (count, size))
                    indices = torch.tensor(positions, dtype=torch.long, device=tokens.device)
                    tokens = blocks.index_select(1, indices).flatten(1, 2)
            elif count != len(positions):
                raise ValueError('packed memory must contain one block per active layer')
        return tokens, size

    def _final_block_inputs(self, memory: Tensor | VisualMemoryBank, visual_queries: Tensor | None,
                            active_layer_indices: Sequence[int] | None) -> tuple[Tensor, Tensor, int]:
        tokens, size = self._select_memory(memory, active_layer_indices)
        batch = tokens.size(0)
        queries = self.shared_queries if visual_queries is None else visual_queries
        if not isinstance(queries, Tensor) or not queries.is_floating_point():
            raise TypeError('visual queries must be floating-point tensors')
        if queries.shape == self.shared_queries.shape:
            queries = queries.unsqueeze(0).expand(batch, -1, -1)
        elif queries.shape != (batch, *self.shared_queries.shape):
            raise ValueError('visual queries must have shape [Q, D] or [B, Q, D]')
        queries = queries.to(dtype=tokens.dtype)
        for index in range(len(self.blocks) - 1):
            queries = self.blocks[index](queries, tokens)
        return queries, tokens, size

    def forward(self, visual_memory: Tensor | VisualMemoryBank, visual_queries: Tensor | None = None, *,
                active_layer_indices: Sequence[int] | None = None) -> Tensor:
        queries, tokens, _ = self._final_block_inputs(visual_memory, visual_queries, active_layer_indices)
        queries = self.blocks[-1](queries, tokens)
        return self.projection(queries.mean(dim=1))

    def forward_with_attribution(self, visual_memory: Tensor | VisualMemoryBank, visual_queries: Tensor | None = None, *,
                                 active_layer_indices: Sequence[int] | None = None) -> VisualReadoutOutput:
        queries, tokens, size = self._final_block_inputs(visual_memory, visual_queries, active_layer_indices)
        queries, attention = self.blocks[-1](queries, tokens, return_weights=True)
        features = self.projection(queries.mean(dim=1))
        layer_weights = _layer_masses(attention, tokens.size(1) // size, size).mean(dim=(1, 2))
        return VisualReadoutOutput(features, layer_weights, attention)
