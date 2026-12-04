from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from ...backbones.visual.pos_embed import build_2d_sincos_position_embedding
from ..common.validation import floating_tensor, positive_ints


def build_2d_sincos_grid(height: int, width: int, embed_dim: int, device=None) -> Tensor:
    positive_ints(height=height, width=width, embed_dim=embed_dim)
    positions = build_2d_sincos_position_embedding((height, width), embed_dim, device=device)
    return positions.reshape(height, width, embed_dim)


class SpatialLayerPositionEncoder(nn.Module):
    def __init__(self, num_layers: int, embed_dim: int, max_grid_size: int):
        super().__init__()
        positive_ints(num_layers=num_layers, max_grid_size=max_grid_size)
        grid = build_2d_sincos_grid(max_grid_size, max_grid_size, embed_dim)
        self.register_buffer('position_grid', grid, persistent=False)
        self.layer_embeddings = nn.Parameter(torch.empty(num_layers, embed_dim))
        nn.init.normal_(self.layer_embeddings, std=0.02)

    @staticmethod
    def grid_shape(patch_count: int, spatial_shape: tuple[int, int] | None) -> tuple[int, int]:
        positive_ints(patch_count=patch_count)
        if spatial_shape is None:
            height = math.isqrt(patch_count)
            while patch_count % height:
                height -= 1
            return height, patch_count // height
        height, width = spatial_shape
        positive_ints(height=height, width=width)
        if height * width != patch_count:
            raise ValueError('spatial grid area must equal the patch count')
        return height, width

    def forward(self, tokens: Tensor, layer_position: int, spatial_shape: tuple[int, int] | None = None) -> Tensor:
        count, embed_dim = self.layer_embeddings.shape
        floating_tensor(tokens, 'projected patches', (None, None, embed_dim))
        if type(layer_position) is not int or not 0 <= layer_position < count:
            raise ValueError('layer position is outside the configured taps')
        height, width = self.grid_shape(tokens.size(1), spatial_shape)
        if height <= self.position_grid.size(0) and width <= self.position_grid.size(1):
            grid = self.position_grid[:height, :width]
        else:
            grid = build_2d_sincos_grid(height, width, embed_dim, device=tokens.device)
        spatial = grid.flatten(0, 1).to(dtype=tokens.dtype)
        return tokens + spatial + self.layer_embeddings[layer_position].to(dtype=tokens.dtype)
