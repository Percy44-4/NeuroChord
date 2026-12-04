from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor, nn

from ...layers.common.norm import accumulation_dtype
from ...layers.common.validation import simplex_rows
from ...structures import AdapterMixtureDiagnostics
from .linear import AdaptedLinear


class AdapterBasisMixture(nn.Module):
    def __init__(self, num_bases: int, site_names=()):
        super().__init__()
        self.num_bases = num_bases
        self.site_names = tuple(site_names)
        if num_bases < 1 or len(set(self.site_names)) != len(self.site_names):
            raise ValueError('expected a positive basis count and unique adapter site names')
        self.register_buffer('_empty_sites', torch.empty(0, num_bases), persistent=False)

    @staticmethod
    def project_logits(logits: Tensor) -> Tensor:
        if not isinstance(logits, Tensor) or not logits.is_floating_point():
            raise TypeError('adapter logits must be a floating-point tensor')
        if logits.ndim not in (1, 2, 3) or logits.size(-1) < 1:
            raise ValueError('expected shared, batched or per-site logits with a nonempty basis axis')
        return logits.to(accumulation_dtype(logits)).softmax(dim=-1)

    def forward(self, logits: Tensor, *, site_aware=False):
        weights = self.project_logits(logits)
        if weights.size(-1) != self.num_bases:
            raise ValueError('subject logits must match the configured number of bases')
        if site_aware or logits.ndim == 3:
            if logits.ndim < 2 or logits.size(-2) != len(self.site_names):
                raise ValueError('expected a coefficient vector for each adapter site')
            return dict(zip(self.site_names, weights.unbind(dim=-2)))
        return weights

    def validate_weights(self, weights) -> None:
        if isinstance(weights, Mapping):
            if weights.keys() != set(self.site_names):
                raise ValueError('site weights must match the enabled adapter sites')
            vectors = weights.values()
            allowed_ndims = (1, 2)
        else:
            vectors = (weights,)
            allowed_ndims = (1, 2, 3)
        checks = []
        for vector in vectors:
            if not isinstance(vector, Tensor) or not vector.is_floating_point():
                raise ValueError('adapter weights must be floating-point tensors')
            if vector.ndim not in allowed_ndims or vector.size(-1) != self.num_bases:
                raise ValueError('invalid adapter weight dimensions or basis count')
            if vector.ndim == 3 and vector.size(-2) != len(self.site_names):
                raise ValueError('adapter weight site count does not match the enabled sites')
            checks.append(simplex_rows(vector).all())
        if checks and not torch.stack(checks).all():
            raise ValueError('adapter weights must be finite, nonnegative and sum to one on the basis axis')

    @staticmethod
    def by_site(weights, names):
        if weights is None:
            return None
        if isinstance(weights, Mapping):
            if set(weights) != set(names):
                raise ValueError('site weights must match the enabled adapter sites')
            return weights
        if weights.ndim in (1, 2):
            return weights
        if weights.ndim != 3 or weights.size(-2) != len(names):
            raise ValueError('expected [K], [B,K], [B,sites,K], or named site weights')
        return dict(zip(names, weights.unbind(dim=-2)))

    @classmethod
    def entropy(cls, weights):
        if isinstance(weights, Mapping):
            return {name: cls.entropy(value) for name, value in weights.items()}
        values = weights.to(accumulation_dtype(weights))
        log_weights = values.clamp_min(torch.finfo(values.dtype).tiny).log()
        return -(values * log_weights).sum(dim=-1)

    @classmethod
    def dominant_basis(cls, weights):
        if isinstance(weights, Mapping):
            return {name: cls.dominant_basis(value) for name, value in weights.items()}
        return weights.argmax(dim=-1)

    def diagnostics(self, sites: Mapping[str, AdaptedLinear],
                    weights: Tensor | Mapping[str, Tensor]) -> AdapterMixtureDiagnostics:
        if sites.keys() != set(self.site_names):
            raise ValueError('diagnostic projections must match the configured adapter sites')
        self.validate_weights(weights)
        if isinstance(weights, Mapping):
            if self.site_names:
                vectors = torch.broadcast_tensors(*(weights[name] for name in self.site_names))
                coefficients = torch.stack(vectors, dim=-2)
            else:
                coefficients = self._empty_sites
        elif weights.ndim == 3:
            coefficients = weights
        else:
            coefficients = weights.unsqueeze(-2).expand(*weights.shape[:-1], len(self.site_names), self.num_bases)
        entropy = self.entropy(coefficients.to(accumulation_dtype(coefficients)))
        norms = [sites[name].adapter_frobenius_norm_sq(vector)
                 for name, vector in zip(self.site_names, coefficients.unbind(dim=-2))]
        norm_sq = torch.stack(norms, dim=-1) if norms else entropy.new_empty(entropy.shape)
        return AdapterMixtureDiagnostics(site_names=self.site_names, entropy=entropy, effective_basis_count=entropy.exp(),
                                        dominant_basis=self.dominant_basis(coefficients), frobenius_norm_sq=norm_sq)

    @classmethod
    def total_frobenius_norm_sq(cls, sites, adapter_weights):
        weights = cls.by_site(adapter_weights, sites)
        reference = adapter_weights if isinstance(adapter_weights, Tensor) else next(iter(weights.values()), None)
        if reference is None:
            raise ValueError('at least one weight tensor is needed to determine the norm dtype and device')
        total = reference.new_zeros(())
        for name, projection in sites.items():
            site_weights = weights[name] if isinstance(weights, Mapping) else weights
            total = total + projection.adapter_frobenius_norm_sq(site_weights)
        return total.expand(reference.size(0)) if not sites and reference.ndim > 1 else total
