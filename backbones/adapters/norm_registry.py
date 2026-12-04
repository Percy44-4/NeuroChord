from __future__ import annotations

from collections.abc import Mapping

from torch import Tensor, nn

from ...layers.common.norm import functional_layer_norm


class FunctionalNormRegistry:
    def __init__(self, root: nn.Module):
        self._norms = {name: module for name, module in root.named_modules() if isinstance(module, nn.LayerNorm)}
        for name, norm in self._norms.items():
            if norm.weight is None or norm.bias is None:
                raise ValueError(f'LayerNorm {name!r} must have both affine weight and bias')

    def named_norm_modules(self) -> dict[str, nn.LayerNorm]:
        return self._norms.copy()

    def clone_affine_params(self) -> dict[str, tuple[Tensor, Tensor]]:
        return {name: (norm.weight.detach().clone(), norm.bias.detach().clone())
                for name, norm in self._norms.items()}

    @staticmethod
    def _affine_pair(name, pair):
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError(f'expected a weight and bias pair for {name}')
        if not all(isinstance(value, Tensor) and value.is_floating_point() for value in pair):
            raise ValueError(f'expected floating-point affine weight and bias for {name}')
        return pair

    @classmethod
    def detach_affine_params(cls, norm_params) -> dict[str, tuple[Tensor, Tensor]]:
        if not isinstance(norm_params, Mapping):
            raise ValueError('expected a mapping of affine weight and bias pairs')
        result = {}
        for name, pair in norm_params.items():
            weight, bias = cls._affine_pair(name, pair)
            result[name] = weight.detach(), bias.detach()
        return result

    def validate_affine_params(self, norm_params) -> None:
        if not isinstance(norm_params, Mapping) or norm_params.keys() != self._norms.keys():
            raise ValueError('affine parameters must match the named LayerNorm modules')
        for name, norm in self._norms.items():
            for value in self._affine_pair(name, norm_params[name]):
                if value.shape != norm.normalized_shape or value.device != norm.weight.device:
                    raise ValueError(f'affine shape or device mismatch for {name}')

    def parameter_count(self) -> int:
        return sum(norm.weight.numel() + norm.bias.numel() for norm in self._norms.values())

    def apply(self, x: Tensor, name: str, norm_params=None) -> Tensor:
        return functional_layer_norm(x, self._norms[name], norm_params, name)
