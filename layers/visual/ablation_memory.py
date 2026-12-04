from __future__ import annotations

from collections.abc import Callable

from torch import Tensor, nn

from ..common.validation import finite_numbers, floating_tensor, positive_ints


class SingleVectorLayerPooler(nn.Module):
    def __init__(self, embed_dim: int, norm_eps: float):
        super().__init__()
        positive_ints(embed_dim=embed_dim)
        finite_numbers(0, False, norm_eps=norm_eps)
        self.norm = nn.LayerNorm(embed_dim, eps=norm_eps)
        self.output = nn.Linear(embed_dim, embed_dim)

    def forward(self, patches: Tensor, layer_projection: Callable[[Tensor], Tensor] | None = None) -> Tensor:
        floating_tensor(patches, 'single-layer patches', (None, None, None))
        token = patches.mean(dim=1, keepdim=True)
        if layer_projection is not None:
            token = layer_projection(token)
        floating_tensor(token, 'pooled projection', (patches.size(0), 1, self.output.in_features))
        return self.output(self.norm(token))
