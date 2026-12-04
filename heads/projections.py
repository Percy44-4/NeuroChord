from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor, nn

from ..layers.common.init import xavier_
from ..layers.common.mlp import ResidualMLP
from ..layers.common.validation import booleans, floating_tensor, positive_ints, probability


class ResidualProjectionBlock(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.0, gated: bool = False):
        super().__init__()
        positive_ints(in_dim=in_dim, hidden_dim=hidden_dim, out_dim=out_dim)
        probability(dropout)
        booleans(gated=gated)
        self.in_dim = in_dim
        self.shortcut = nn.Identity() if in_dim == out_dim else xavier_(nn.Linear(in_dim, out_dim))
        self.residual = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
            xavier_(nn.Linear(hidden_dim, out_dim)),
        )
        self.gate = nn.Linear(in_dim, out_dim) if gated else None

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim < 2 or x.size(-1) != self.in_dim or not x.is_floating_point():
            raise ValueError('expected batched floating-point features of the configured width')
        delta = self.residual(x)
        if self.gate is not None:
            delta = delta * self.gate(x).sigmoid()
        return self.shortcut(x) + delta


class ModalProjectionHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int, dropout: float = 0.0, eps: float = 1e-5):
        super().__init__()
        positive_ints(in_dim=in_dim, out_dim=out_dim, hidden_dim=hidden_dim)
        self.input = xavier_(nn.Linear(in_dim, out_dim))
        self.refine = ResidualMLP(out_dim, hidden_dim, dropout, eps=eps, gated=True)
        self.output_norm = nn.LayerNorm(out_dim, eps=eps)

    def forward(self, x: Tensor) -> Tensor:
        return self.output_norm(self.refine(self.input(x)))


class MultiLayerProjector(nn.Module):
    def __init__(self, input_dims: Sequence[int], embed_dim: int):
        super().__init__()
        if not input_dims:
            raise ValueError('at least one tapped layer is required')
        positive_ints(embed_dim=embed_dim)
        for width in input_dims:
            positive_ints(input_width=width)
        self.projections = nn.ModuleList(xavier_(nn.Linear(width, embed_dim)) for width in input_dims)

    def project_layer(self, index: int, tokens: Tensor) -> Tensor:
        if type(index) is not int or not 0 <= index < len(self.projections):
            raise ValueError('projection index is outside the configured visual taps')
        projection = self.projections[index]
        floating_tensor(tokens, 'layer tokens', (None, None, projection.in_features))
        if tokens.device != projection.weight.device:
            raise ValueError('patch tokens and layer projection must be on the same device')
        return projection(tokens.to(dtype=projection.weight.dtype))

    def forward(self, layers: Sequence[Tensor]) -> tuple[Tensor, ...]:
        if len(layers) != len(self.projections):
            raise ValueError('expected exactly one patch sequence per tapped layer')
        batch = layers[0].size(0)
        if any(tokens.size(0) != batch for tokens in layers):
            raise ValueError('all visual taps must share their batch dimension')
        return tuple(self.project_layer(i, tokens) for i, tokens in enumerate(layers))
