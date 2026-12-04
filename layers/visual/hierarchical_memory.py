from __future__ import annotations

from collections.abc import Sequence
from functools import partial

import torch
from torch import Tensor, nn

from ...config import VisualMemoryConfig
from ...heads.projections import MultiLayerProjector
from ...structures import VisualFeatureTap, VisualMemoryBank
from ..common.norm import accumulation_dtype
from ..common.validation import distinct_indices, floating_tensor
from .ablation_memory import SingleVectorLayerPooler
from .intra_layer_compressor import IntraLayerCompressor
from .position_encoding import SpatialLayerPositionEncoder


def _layer_positions(available: tuple[int, ...], requested: Sequence[int]) -> tuple[int, ...]:
    requested = tuple(requested)
    distinct_indices(requested)
    if not requested or not set(requested).issubset(available):
        raise ValueError('active layers must be a nonempty selection of available backbone layer IDs')
    return tuple(available.index(layer) for layer in requested)


class HierarchicalVisualMemory(nn.Module):
    def __init__(self, config: VisualMemoryConfig):
        super().__init__()
        self.config = config
        count = len(config.selected_layers)
        self.layer_projections = MultiLayerProjector((config.input_dim,) * count, config.embed_dim)
        if config.use_hierarchical_memory:
            self.summary_tokens_per_layer = config.summary_tokens_per_layer
            self.position_encoder = SpatialLayerPositionEncoder(count, config.embed_dim, config.max_grid_size)
            self.compressor = IntraLayerCompressor(config.embed_dim, self.summary_tokens_per_layer, config.num_heads,
                                                   config.mlp_ratio, config.dropout, config.norm_eps)
            self.pooler = None
        else:
            self.summary_tokens_per_layer = 1
            self.position_encoder = self.compressor = None
            self.pooler = SingleVectorLayerPooler(config.embed_dim, config.norm_eps)

    def build_bank(self, layer_patch_tokens: Tensor | Sequence[Tensor] | VisualFeatureTap,
                   spatial_shapes: Sequence[tuple[int, int]] | None = None, *, return_weights: bool = False,
                   active_layer_indices: Sequence[int] | None = None) -> VisualMemoryBank:
        configured = self.config.selected_layers
        source_ids = None
        if isinstance(layer_patch_tokens, VisualFeatureTap):
            if spatial_shapes is not None:
                raise ValueError('tapped features already carry spatial grids')
            source_ids = layer_patch_tokens.selected_layers
            spatial_shapes = layer_patch_tokens.spatial_shapes
            layers = layer_patch_tokens.layer_tokens
        elif isinstance(layer_patch_tokens, Tensor):
            floating_tensor(layer_patch_tokens, 'stacked taps', (None, None, None, self.config.input_dim))
            layers = layer_patch_tokens.unbind(1)
        else:
            layers = layer_patch_tokens
        if not isinstance(layers, Sequence) or not len(layers):
            raise ValueError('expected a nonempty sequence of visual taps')
        if spatial_shapes is not None and len(spatial_shapes) != len(layers):
            raise ValueError('expected one spatial grid per supplied tap')

        selected = (source_ids or configured) if active_layer_indices is None else tuple(active_layer_indices)
        projection_positions = _layer_positions(configured, selected)
        if source_ids is not None:
            source_positions = _layer_positions(source_ids, selected)
        elif len(layers) == len(configured):
            source_positions = projection_positions
        elif len(layers) == len(selected):
            source_positions = range(len(selected))
        else:
            raise ValueError('supply all configured taps, or exactly the requested taps in active order')

        summaries, weights = [], []
        batch = None
        for source, position in zip(source_positions, projection_positions):
            patches = layers[source]
            floating_tensor(patches, 'layer patches', (batch, None, self.config.input_dim))
            batch = patches.size(0)
            shape = None if spatial_shapes is None else spatial_shapes[source]
            project = partial(self.layer_projections.project_layer, position)
            if self.pooler is not None:
                if shape is not None:
                    SpatialLayerPositionEncoder.grid_shape(patches.size(1), shape)
                summary = self.pooler(patches, project)
                if return_weights:
                    uniform = summary.new_full((1, 1, 1, 1), 1 / patches.size(1), dtype=accumulation_dtype(summary))
                    weights.append(uniform.expand(batch, 1, 1, patches.size(1)))
            else:
                keys = self.position_encoder(project(patches), position, shape)
                summary = self.compressor(keys, return_weights=return_weights)
                if return_weights:
                    summary, attention = summary
                    weights.append(attention)
            summaries.append(summary)

        memory = torch.cat(summaries, dim=1)
        size = self.summary_tokens_per_layer
        offsets = tuple(range(0, memory.size(1) + 1, size))
        return VisualMemoryBank(memory, selected, size, offsets, tuple(weights) if return_weights else None)

    def forward(self, layer_patch_tokens: Tensor | Sequence[Tensor] | VisualFeatureTap,
                spatial_shapes: Sequence[tuple[int, int]] | None = None, *,
                active_layer_indices: Sequence[int] | None = None) -> Tensor:
        return self.build_bank(layer_patch_tokens, spatial_shapes, active_layer_indices=active_layer_indices).memory

    def slice_layer(self, memory: Tensor | VisualMemoryBank, layer_position: int) -> Tensor:
        if isinstance(memory, VisualMemoryBank):
            if type(layer_position) is not int or not 0 <= layer_position < len(memory.selected_layers):
                raise ValueError('layer position is outside the bank')
            start, stop = memory.layer_offsets[layer_position:layer_position + 2]
            return memory.memory[:, start:stop]
        floating_tensor(memory, 'visual memory', (None, None, self.config.embed_dim))
        size = self.summary_tokens_per_layer
        count, remainder = divmod(memory.size(1), size)
        if remainder or count > len(self.config.selected_layers):
            raise ValueError('memory must contain complete blocks of layer summaries')
        if type(layer_position) is not int or not 0 <= layer_position < count:
            raise ValueError('layer position is outside the packed memory')
        return memory.narrow(1, layer_position * size, size)
