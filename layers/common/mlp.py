from __future__ import annotations

from torch import Tensor, nn
from torch.nn import functional as F

from .drop_path import DropPath
from .validation import positive_ints, probability


class FeedForward(nn.Module):
    def __init__(self, width: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        positive_ints(width=width, hidden_dim=hidden_dim)
        probability(dropout)
        self.fc1 = nn.Linear(width, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.fc2(self.dropout(F.gelu(self.fc1(x)))))


class GatedFeedForward(nn.Module):
    def __init__(self, width: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        positive_ints(width=width, hidden_dim=hidden_dim)
        probability(dropout)
        self.value_gate = nn.Linear(width, 2 * hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        value, gate = self.value_gate(x).chunk(2, dim=-1)
        return self.dropout(self.out_proj(self.dropout(value * F.silu(gate))))


class ResidualMLP(nn.Module):
    def __init__(self, width: int, hidden_dim: int, dropout: float = 0.0, drop_path: float = 0.0,
                 eps: float = 1e-5, gated: bool = False):
        super().__init__()
        self.norm = nn.LayerNorm(width, eps=eps)
        self.transform = (GatedFeedForward if gated else FeedForward)(width, hidden_dim, dropout)
        self.drop_path = DropPath(drop_path)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.drop_path(self.transform(self.norm(x)))
