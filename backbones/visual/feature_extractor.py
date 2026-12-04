from collections.abc import Iterable, Iterator, Mapping
from contextlib import nullcontext

import torch
from torch import Tensor, nn

from ...config import VisualBackboneConfig
from ...structures import VisualFeatureTap
from .intern_vit import InternViTBackbone, _layer_indices


class MultiLayerVisualExtractor(nn.Module):
    def __init__(self, backbone_config: VisualBackboneConfig, selected_layers: Iterable[int]):
        super().__init__()
        self.selected_layers = _layer_indices(selected_layers, backbone_config.depth)
        self.chunk_size = backbone_config.chunk_size
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        self.backbone = InternViTBackbone(backbone_config)

    def load_internvit_weights(self, mapping: Mapping[str, Tensor]) -> None:
        self.backbone.load_internvit_weights(mapping)

    def iter_chunks(self, images: Tensor) -> Iterator[VisualFeatureTap]:
        if images.ndim != 4 or images.shape[0] == 0:
            raise ValueError("expected a nonempty batch of images shaped [batch, channels, height, width]")
        for start in range(0, images.shape[0], self.chunk_size):
            with torch.no_grad() if self.backbone.frozen else nullcontext():
                chunk = images[start : start + self.chunk_size]
                tokens, grids = self.backbone.forward_layers(chunk, self.selected_layers)
            yield VisualFeatureTap(
                layer_tokens=tuple(tokens), spatial_shapes=tuple(grids), selected_layers=self.selected_layers
            )

    def forward(self, images: Tensor) -> VisualFeatureTap:
        chunks = list(self.iter_chunks(images))
        if len(chunks) == 1:
            return chunks[0]
        return VisualFeatureTap(
            layer_tokens=tuple(torch.cat(parts, dim=0) for parts in zip(*(chunk.layer_tokens for chunk in chunks))),
            spatial_shapes=chunks[0].spatial_shapes,
            selected_layers=self.selected_layers,
        )
