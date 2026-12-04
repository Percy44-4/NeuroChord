from __future__ import annotations

import torch
from torch import Tensor, nn

from ...layers.common.init import init_low_rank_
from ...layers.common.norm import accumulation_dtype


class LowRankAdapterBasis(nn.Module):
    def __init__(self, in_features, out_features, num_bases, rank):
        super().__init__()
        if min(in_features, out_features, num_bases, rank) < 1:
            raise ValueError('adapter dimensions must be positive')
        self.in_features = in_features
        self.out_features = out_features
        self.num_bases = num_bases
        self.rank = rank
        self.down_bases = nn.Parameter(torch.empty(num_bases, rank, in_features))
        self.up_bases = nn.Parameter(torch.empty(num_bases, out_features, rank))
        init_low_rank_(self.down_bases, self.up_bases)

    @staticmethod
    def _slice(selection, size):
        if type(selection) is int:
            if not -size <= selection < size:
                raise IndexError('adapter index out of range')
            index = selection % size
            return slice(index, index + 1)
        if not isinstance(selection, slice):
            raise TypeError('adapter selection must be an integer or a slice')
        start, stop, step = selection.indices(size)
        if step <= 0 or start >= stop:
            raise ValueError('adapter slice must have a positive step and a nonempty selection')
        return slice(start, stop, step)

    def _factors(self, basis_slice, rank_slice):
        bases = self._slice(basis_slice, self.num_bases)
        ranks = self._slice(rank_slice, self.rank)
        return self.down_bases[bases, ranks, :], self.up_bases[bases, :, ranks], bases

    def _weights(self, weights, bases, count):
        if not isinstance(weights, Tensor) or not weights.is_floating_point():
            raise ValueError('adapter weights must be a floating-point tensor')
        if weights.device != self.down_bases.device:
            raise ValueError('adapter weights must be on the adapter device')
        if weights.ndim not in (1, 2):
            raise ValueError('adapter weights must be [K] or [B,K]')
        if weights.size(-1) == self.num_bases:
            return weights[..., bases]
        if weights.size(-1) != count:
            raise ValueError('adapter weights must match the selected bases')
        return weights

    def forward(self, x: Tensor, adapter_weights: Tensor | None = None, *, basis_slice=slice(None),
                rank_slice=slice(None)) -> Tensor:
        if not isinstance(x, Tensor) or not x.is_floating_point():
            raise ValueError('adapter input must be a floating-point tensor')
        if x.ndim < 1 or x.size(-1) != self.in_features or x.device != self.down_bases.device:
            raise ValueError('adapter input must have the configured width and be on the adapter device')
        down, up, bases = self._factors(basis_slice, rank_slice)
        if adapter_weights is None:
            return x.new_zeros((*x.shape[:-1], self.out_features))
        weights = self._weights(adapter_weights, bases, down.size(0))
        if weights.ndim == 2 and (x.ndim < 2 or weights.size(0) != x.size(0)):
            raise ValueError('batched adapter weights must match the input batch')
        hidden = torch.einsum('...i,kri->...kr', x, down)
        weights = weights.to(hidden.dtype)
        if weights.ndim == 2:
            weights = weights.reshape(weights.size(0), *([1] * (x.ndim - 2)), weights.size(1))
        return torch.einsum('...kr,kor->...o', hidden * weights.unsqueeze(-1), up)

    def basis_gram_matrix(self, *, basis_slice=slice(None), rank_slice=slice(None)) -> Tensor:
        down, up, _ = self._factors(basis_slice, rank_slice)
        count, rank = down.shape[:2]
        left = up.transpose(1, 2).flatten(0, 1).to(accumulation_dtype(up))
        right = down.flatten(0, 1).to(accumulation_dtype(down))
        with torch.autocast(device_type=down.device.type, enabled=False):
            up_gram = left @ left.T
            down_gram = right @ right.T
            return (up_gram * down_gram).reshape(count, rank, count, rank).sum(dim=(1, 3))

    def basis_cosine_similarity(self, *, basis_slice=slice(None), rank_slice=slice(None)) -> Tensor:
        gram = self.basis_gram_matrix(basis_slice=basis_slice, rank_slice=rank_slice)
        norms = gram.diagonal().clamp_min(0).sqrt()
        denominator = norms[:, None] * norms[None, :]
        return gram / torch.where(denominator > 0, denominator, torch.ones_like(denominator))

    def frobenius_norm_sq(self, adapter_weights: Tensor, *, basis_slice=slice(None), rank_slice=slice(None)) -> Tensor:
        gram = self.basis_gram_matrix(basis_slice=basis_slice, rank_slice=rank_slice)
        weights = self._weights(adapter_weights, self._slice(basis_slice, self.num_bases), gram.size(0))
        weights = weights.to(gram.dtype)
        with torch.autocast(device_type=gram.device.type, enabled=False):
            return ((weights @ gram) * weights).sum(dim=-1).clamp_min(0)
