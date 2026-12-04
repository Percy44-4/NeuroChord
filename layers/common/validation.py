from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor


def positive_ints(**values):
    for name, value in values.items():
        if type(value) is not int or value < 1:
            raise ValueError(f'{name} must be a positive integer')


def finite_numbers(minimum, inclusive, **values):
    for name, value in values.items():
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f'{name} must be finite')
        if value < minimum or (not inclusive and value == minimum):
            raise ValueError(f'{name} is outside its allowed range')


def probability(value):
    finite_numbers(0, True, dropout=value)
    if value >= 1:
        raise ValueError('dropout must be less than one')


def distinct_indices(values, upper=None):
    if not isinstance(values, tuple) or any(type(i) is not int or i < 0 for i in values):
        raise ValueError('layer indices must be a tuple of nonnegative integers')
    if len(set(values)) != len(values) or (upper is not None and any(i >= upper for i in values)):
        raise ValueError('layer indices must be distinct and in range')


def attention_dimensions(dim, heads, ratio, dropout):
    positive_ints(embed_dim=dim, num_heads=heads)
    finite_numbers(0, False, mlp_ratio=ratio)
    probability(dropout)
    if dim % heads or int(dim * ratio) < 1:
        raise ValueError('invalid attention head or feed-forward width')


def booleans(**values: bool) -> None:
    for name, value in values.items():
        if type(value) is not bool:
            raise ValueError(f'{name} must be a boolean')


def floating_tensor(x: Tensor, name: str, shape: Sequence[int | None]) -> None:
    if not isinstance(x, Tensor) or not x.is_floating_point():
        raise TypeError(f'{name} must be a floating-point tensor')
    if x.ndim != len(shape) or any(size is not None and actual != size for size, actual in zip(shape, x.shape)):
        raise ValueError(f'{name}: expected shape {tuple(shape)}, got {tuple(x.shape)}')
    if any(size == 0 for size in x.shape):
        raise ValueError(f'{name} cannot have empty axes')


def compatible_tensors(reference: Tensor, *others: Tensor) -> None:
    for tensor in others:
        if tensor.device != reference.device or tensor.dtype != reference.dtype:
            raise ValueError('input tensors must share a device and dtype')


def simplex_rows(weights: Tensor) -> Tensor:
    if not isinstance(weights, Tensor) or not weights.is_floating_point():
        raise TypeError('probability weights must be a floating-point tensor')
    if weights.ndim < 1 or weights.size(-1) == 0:
        raise ValueError('probability weights require a nonempty final axis')
    dtype = torch.float64 if weights.dtype == torch.float64 else torch.float32
    values = weights.detach().to(dtype)
    tolerance = max(1e-6, torch.finfo(weights.dtype).eps)
    valid_values = (torch.isfinite(values) & (values >= 0)).all(dim=-1)
    return valid_values & ((values.sum(dim=-1) - 1).abs() <= tolerance)


def padding_mask(mask: Tensor, batch: int, length: int, device: torch.device) -> None:
    if not isinstance(mask, Tensor) or mask.dtype != torch.bool:
        raise TypeError('key_padding_mask must be boolean with True for padding')
    if mask.shape != (batch, length) or mask.device != device:
        raise ValueError('key_padding_mask must be [batch, key length] on the input device')
