from __future__ import annotations

from torch import Tensor, nn

from .basis import LowRankAdapterBasis


class AdaptedLinear(nn.Module):
    def __init__(self, in_features, out_features, num_bases, rank, adapter_scale=1.0,
                 bias=True, enable_adapter=True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.adapter_scale = adapter_scale
        self.adapter = LowRankAdapterBasis(in_features, out_features, num_bases, rank) if enable_adapter else None

    def forward(self, x: Tensor, adapter_weights: Tensor | None = None) -> Tensor:
        base = self.linear(x)
        if self.adapter is None or adapter_weights is None:
            return base
        return base + self.adapter_scale * self.adapter(x, adapter_weights)

    def adapter_frobenius_norm_sq(self, adapter_weights: Tensor) -> Tensor:
        if self.adapter is None:
            return adapter_weights.new_zeros(adapter_weights.shape[:-1])
        return self.adapter_scale ** 2 * self.adapter.frobenius_norm_sq(adapter_weights)
