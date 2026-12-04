from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .validation import finite_numbers, positive_ints


def trunc_normal_(tensor: Tensor, std: float = 0.02) -> Tensor:
    finite_numbers(0, False, std=std)
    return nn.init.trunc_normal_(tensor, std=std, a=-2 * std, b=2 * std)


def kaiming_(weight: Tensor) -> Tensor:
    if weight.ndim < 2:
        raise ValueError('Kaiming initialization requires fan-in and fan-out axes')
    return nn.init.kaiming_uniform_(weight, a=math.sqrt(5))


def xavier_(layer: nn.Linear, gain: float = 1.0) -> nn.Linear:
    finite_numbers(0, False, gain=gain)
    nn.init.xavier_uniform_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


def layer_scale(width: int, initial_value: float) -> nn.Parameter:
    positive_ints(width=width)
    finite_numbers(0, True, initial_value=initial_value)
    return nn.Parameter(torch.full((width,), float(initial_value)))


def init_low_rank_(down: Tensor, up: Tensor) -> None:
    if down.ndim != 3 or up.ndim != 3 or down.shape[:2] != (up.size(0), up.size(2)):
        raise ValueError('expected banks [bases, rank, input] and [bases, output, rank]')
    with torch.no_grad():
        for matrix in down.unbind():
            kaiming_(matrix)
        nn.init.normal_(up, std=0.01 / math.sqrt(down.size(1)))
