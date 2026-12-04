from __future__ import annotations

from torch import Tensor, nn
from torch.nn import functional as F

from ..config import RetrievalHeadConfig
from .projections import ResidualProjectionBlock


class SharedRetrievalHead(nn.Module):
    def __init__(self, config: RetrievalHeadConfig, *, gated: bool = False):
        super().__init__()
        self.project = ResidualProjectionBlock(config.input_dim, config.hidden_dim, config.embed_dim,
                                               config.dropout, gated=gated)

    def forward(self, x: Tensor) -> Tensor:
        out = self.project(x)
        return F.normalize(out.float(), p=2, dim=-1).to(out.dtype)
