from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .validation import finite_numbers, floating_tensor, positive_ints


NormAffines = Mapping[str, tuple[Tensor, Tensor]]


def accumulation_dtype(x: Tensor) -> torch.dtype:
    return torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-6):
        super().__init__()
        positive_ints(width=width)
        finite_numbers(0, False, eps=eps)
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        if not x.is_floating_point() or not x.ndim or x.size(-1) != self.weight.numel():
            raise ValueError('RMSNorm requires floating-point input with matching final width')
        values = x.to(accumulation_dtype(x))
        inv_rms = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + self.eps)
        return (values * inv_rms * self.weight).to(x.dtype)


def functional_layer_norm(
    x: Tensor, module: nn.LayerNorm, norm_params: NormAffines | None = None, name: str | None = None,
) -> Tensor:
    if norm_params is None:
        weight, bias = module.weight, module.bias
    else:
        if name not in norm_params:
            raise ValueError(f'missing functional normalization parameters for {name}')
        weight, bias = norm_params[name]
        if weight.shape != module.normalized_shape or bias.shape != module.normalized_shape:
            raise ValueError(f'incorrect affine shape for {name}')
        if weight.device != x.device or bias.device != x.device:
            raise ValueError(f'affine parameters for {name} must be on the input device')
    dtype = accumulation_dtype(x)
    result = F.layer_norm(
        x.to(dtype), module.normalized_shape,
        None if weight is None else weight.to(dtype), None if bias is None else bias.to(dtype), module.eps,
    )
    return result.to(x.dtype)


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        positive_ints(channels=channels)
        finite_numbers(0, False, eps=eps)
        self.norm = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: Tensor) -> Tensor:
        floating_tensor(x, 'feature map', (None, self.norm.normalized_shape[0], None, None))
        return functional_layer_norm(x.movedim(1, -1), self.norm).movedim(-1, 1)
