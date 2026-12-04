from __future__ import annotations

from torch import Tensor, nn

from .validation import probability as validate_probability


def drop_path(x: Tensor, drop_probability: float = 0.0, training: bool = False) -> Tensor:
    validate_probability(drop_probability)
    if not training or not drop_probability:
        return x
    if not x.is_floating_point() or not x.ndim:
        raise ValueError('stochastic depth requires a batch of floating-point residuals')
    keep = 1.0 - drop_probability
    shape = (x.size(0),) + (1,) * (x.ndim - 1)
    return x * x.new_empty(shape).bernoulli_(keep).div_(keep)


class DropPath(nn.Module):
    def __init__(self, probability: float = 0.0):
        super().__init__()
        validate_probability(probability)
        self.probability = probability

    def forward(self, x: Tensor) -> Tensor:
        return drop_path(x, self.probability, self.training)
