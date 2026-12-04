from __future__ import annotations

from contextlib import contextmanager

import torch
from torch import Tensor, nn

from ...backbones.adapters.mixture import AdapterBasisMixture
from ...backbones.adapters.norm_registry import FunctionalNormRegistry
from ...structures import AdapterInitializationOutput, PersonalizedState
from ..common.norm import accumulation_dtype


@contextmanager
def target_mode(*roots: nn.Module):
    modes = {module: module.training for root in roots for module in root.modules()}
    try:
        for module in modes:
            module.training = False
        yield
    finally:
        for module, mode in modes.items():
            module.training = mode


@contextmanager
def freeze_source_modules(roots):
    roots = tuple(roots)
    trainable = {p for root in roots for p in root.parameters() if p.requires_grad}
    try:
        for parameter in trainable:
            parameter.requires_grad_(False)
        with target_mode(*roots):
            yield
    finally:
        for parameter in trainable:
            parameter.requires_grad_(True)


def resolve_source_roots(neural_encoder, encode_visual_fn, encode_neural_fn, source_module=None):
    roots = {neural_encoder}
    if source_module is not None:
        roots.add(source_module)
    for callback in (encode_visual_fn, encode_neural_fn):
        owner = callback if isinstance(callback, nn.Module) else getattr(callback, '__self__', None)
        if isinstance(owner, nn.Module):
            roots.add(owner)
        elif source_module is None:
            raise ValueError('supply source_module for callbacks not bound to a source module')
    return roots


def detach_norm_params(norms) -> dict[str, tuple[Tensor, Tensor]]:
    return FunctionalNormRegistry.detach_affine_params(norms)


def build_personalized_state(queries: Tensor, logits: Tensor, norms, *, copy: bool = True) -> PersonalizedState:
    queries = queries.detach()
    logits = logits.detach().to(dtype=accumulation_dtype(logits), copy=copy)
    affines = detach_norm_params(norms)
    if copy:
        queries = queries.clone()
        affines = {name: (weight.clone(), bias.clone()) for name, (weight, bias) in affines.items()}
    return PersonalizedState(queries, logits, AdapterBasisMixture.project_logits(logits), affines)


class SubjectStateManager:
    @staticmethod
    def clone_target_leaves(init_output: AdapterInitializationOutput, neural_encoder: nn.Module, *,
                            train_visual: bool = True, train_neural: bool = True
                            ) -> tuple[Tensor, Tensor, dict[str, tuple[Tensor, Tensor]]]:
        source_queries = init_output.visual_queries
        query_dtype = accumulation_dtype(source_queries) if train_visual else source_queries.dtype
        queries = source_queries.detach().to(dtype=query_dtype, copy=True).requires_grad_(train_visual)
        source_logits = init_output.adapter_logits
        logits = source_logits.detach().to(dtype=accumulation_dtype(source_logits), copy=True)
        logits.requires_grad_(train_neural and getattr(neural_encoder, 'has_adapters', True))
        norms = neural_encoder.clone_norm_affine_params()
        if train_neural:
            norms = {name: (weight.to(accumulation_dtype(weight)).requires_grad_(True),
                            bias.to(accumulation_dtype(bias)).requires_grad_(True))
                     for name, (weight, bias) in norms.items()}
        return queries, logits, norms

    @classmethod
    def initial_state(cls, init_output: AdapterInitializationOutput, neural_encoder: nn.Module) -> PersonalizedState:
        leaves = cls.clone_target_leaves(init_output, neural_encoder, train_visual=False, train_neural=False)
        return build_personalized_state(*leaves, copy=False)

    @staticmethod
    def validate_compatibility(state: PersonalizedState, model: nn.Module) -> None:
        shared = model.visual_readout.shared_queries
        if state.visual_queries.shape != shared.shape or state.visual_queries.device != shared.device:
            raise ValueError('personalized queries must match the model query shape and device')
        mixture = model.neural_encoder.adapter_mixture
        if state.adapter_logits.shape != (mixture.num_bases,):
            raise ValueError('personalized logits must match the model basis count')
        mixture.validate_weights(state.adapter_weights)
        with torch.no_grad():
            implied = mixture.project_logits(state.adapter_logits)
            tolerance = max(1e-6, torch.finfo(state.adapter_weights.dtype).eps)
            if not torch.allclose(state.adapter_weights.to(implied), implied, atol=tolerance, rtol=tolerance):
                raise ValueError('personalized weights are inconsistent with their mixture logits')
        model.neural_encoder.norm_registry.validate_affine_params(state.norm_params)

    @classmethod
    def validate_state(cls, model: nn.Module, state: PersonalizedState) -> None:
        cls.validate_compatibility(state, model)

    @staticmethod
    @torch.no_grad()
    def state_delta_summary(initial_state: PersonalizedState, final_state: PersonalizedState) -> dict[str, Tensor]:
        def difference(before, after):
            if before.device != after.device or before.shape != after.shape:
                raise ValueError('states must have matching tensor shapes and devices')
            dtype = torch.promote_types(accumulation_dtype(before), accumulation_dtype(after))
            return after.to(dtype) - before.to(dtype)

        if initial_state.norm_params.keys() != final_state.norm_params.keys():
            raise ValueError('states must contain the same functional normalization sites')
        query_drift = difference(initial_state.visual_queries, final_state.visual_queries).norm()
        weight_sq, bias_sq = query_drift.new_zeros(()), query_drift.new_zeros(())
        for name, (weight, bias) in initial_state.norm_params.items():
            new_weight, new_bias = final_state.norm_params[name]
            weight_sq = weight_sq + difference(weight, new_weight).square().sum()
            bias_sq = bias_sq + difference(bias, new_bias).square().sum()
        return {
            'query_drift_l2': query_drift,
            'logit_drift_l2': difference(initial_state.adapter_logits, final_state.adapter_logits).norm(),
            'weight_l1_shift': difference(initial_state.adapter_weights, final_state.adapter_weights).abs().sum(),
            'norm_weight_drift_l2': weight_sq.sqrt(), 'norm_bias_drift_l2': bias_sq.sqrt(),
        }


state_delta_summary = SubjectStateManager.state_delta_summary
