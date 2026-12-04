from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...config import ReciprocalCalibrationConfig
from ...structures import NeuralStepLoss, VisualStepLoss
from ..common.norm import accumulation_dtype
from ..common.validation import finite_numbers, floating_tensor


def _gram(left: Tensor, right: Tensor) -> Tensor:
    floating_tensor(left, 'left features', (None, None))
    floating_tensor(right, 'right features', (None, left.size(1)))
    if left.device != right.device:
        raise ValueError('feature matrices must share a device')
    dtype = torch.promote_types(accumulation_dtype(left), accumulation_dtype(right))
    with torch.autocast(device_type=left.device.type, enabled=False):
        return left.to(dtype) @ right.to(dtype).T


def relationship_distribution(similarity: Tensor, temperature: float) -> Tensor:
    floating_tensor(similarity, 'relationship similarities', (None, None))
    finite_numbers(0, False, temperature=temperature)
    return (similarity.to(accumulation_dtype(similarity)) / temperature).softmax(dim=1)


def symmetric_retrieval_cross_entropy(similarity: Tensor, temperature: float) -> Tensor:
    floating_tensor(similarity, 'paired similarities', (None, None))
    if similarity.size(0) != similarity.size(1):
        raise ValueError('paired retrieval requires one image per neural example')
    finite_numbers(0, False, temperature=temperature)
    logits = similarity.to(accumulation_dtype(similarity)) / temperature
    targets = torch.arange(logits.size(0), device=logits.device)
    neural_to_image = F.cross_entropy(logits, targets)
    image_to_neural = F.cross_entropy(logits.T, targets)
    return (neural_to_image + image_to_neural) * 0.5


def _log_on_support(probabilities: Tensor, eps: float) -> Tensor:
    floor = max(eps, torch.finfo(probabilities.dtype).tiny)
    return probabilities.masked_fill(probabilities == 0, floor).log()


def empirical_joint_mutual_information(p_e: Tensor, p_v: Tensor, eps: float) -> Tensor:
    floating_tensor(p_e, 'neural relationships', (None, None))
    floating_tensor(p_v, 'visual relationships', (p_e.size(0), None))
    finite_numbers(0, False, eps=eps)
    if p_e.device != p_v.device:
        raise ValueError('neural and visual distributions must share a device')
    dtype = torch.promote_types(accumulation_dtype(p_e), accumulation_dtype(p_v))
    with torch.autocast(device_type=p_e.device.type, enabled=False):
        neural = p_e.to(dtype)
        visual = p_v.to(dtype)
        joint = (neural.T @ visual) / neural.size(0)
        log_e = _log_on_support(joint.sum(dim=1, keepdim=True), eps)
        log_v = _log_on_support(joint.sum(dim=0, keepdim=True), eps)
        log_ratio = _log_on_support(joint, eps) - log_e - log_v
        return (joint * log_ratio).sum()


def visual_geometry_anchor_loss(current_gram: Tensor, baseline_gram: Tensor) -> Tensor:
    floating_tensor(current_gram, 'visual Gram matrix', (None, None))
    if current_gram.size(0) != current_gram.size(1):
        raise ValueError('visual geometry requires a square Gram matrix')
    floating_tensor(baseline_gram, 'baseline Gram matrix', current_gram.shape)
    dtype = torch.promote_types(accumulation_dtype(current_gram), accumulation_dtype(baseline_gram))
    difference = current_gram.to(dtype) - baseline_gram.to(dtype)
    return difference.square().sum()


def rowwise_jensen_shannon_divergence(p_e: Tensor, p_v: Tensor, eps: float) -> Tensor:
    floating_tensor(p_e, 'neural relationships', (None, None))
    floating_tensor(p_v, 'visual relationships', p_e.shape)
    finite_numbers(0, False, eps=eps)
    dtype = torch.promote_types(accumulation_dtype(p_e), accumulation_dtype(p_v))
    left, right = p_e.to(dtype), p_v.to(dtype)
    log_mix = _log_on_support((left + right) * 0.5, eps)
    kl_e = (left * (_log_on_support(left, eps) - log_mix)).sum(dim=1)
    kl_v = (right * (_log_on_support(right, eps) - log_mix)).sum(dim=1)
    return ((kl_e + kl_v) * 0.5).mean()


class ReciprocalObjectiveSuite(nn.Module):
    def __init__(self, config: ReciprocalCalibrationConfig):
        super().__init__()
        self.config = config

    def visual_objective(
        self,
        z_e_fixed: Tensor,
        z_i: Tensor,
        teacher_e: Tensor | None,
        baseline_gram: Tensor | None,
    ) -> VisualStepLoss:
        cfg = self.config
        similarity = _gram(z_e_fixed.detach(), z_i)
        paired = symmetric_retrieval_cross_entropy(similarity, cfg.pair_temperature)
        total = paired
        mi = geometry = paired.new_zeros(())
        if cfg.enable_mi_loss or cfg.enable_geo_loss:
            current_gram = _gram(z_i, z_i)
            if cfg.enable_mi_loss:
                if teacher_e is None:
                    raise ValueError('mutual information requires neural teacher relationships')
                relationships = relationship_distribution(current_gram, cfg.relation_temperature)
                mi = empirical_joint_mutual_information(teacher_e.detach(), relationships, cfg.eps)
                total = total - cfg.lambda_mi * mi
            if cfg.enable_geo_loss:
                if baseline_gram is None:
                    raise ValueError('visual geometry requires the baseline Gram matrix')
                geometry = visual_geometry_anchor_loss(current_gram, baseline_gram.detach())
                total = total + cfg.lambda_geo * geometry
        return VisualStepLoss(total=total, paired=paired, mutual_information=mi, geometry=geometry)

    def neural_objective(
        self,
        z_e: Tensor,
        z_i_fixed: Tensor,
        teacher_v: Tensor | None,
        adapter_reg: Tensor | None,
    ) -> NeuralStepLoss:
        cfg = self.config
        similarity = _gram(z_e, z_i_fixed.detach())
        paired = symmetric_retrieval_cross_entropy(similarity, cfg.pair_temperature)
        total = paired
        relation = paired.new_zeros(())
        if cfg.enable_relation_transfer:
            if teacher_v is None:
                raise ValueError('relation transfer requires visual teacher relationships')
            neural_relationships = relationship_distribution(similarity, cfg.relation_temperature)
            relation = rowwise_jensen_shannon_divergence(neural_relationships, teacher_v.detach(), cfg.eps)
            total = total + cfg.lambda_rel * relation
        regularizer = paired.new_zeros(())
        if cfg.enable_adapter_reg and adapter_reg is not None:
            floating_tensor(adapter_reg, 'adapter regularizer', ())
            regularizer = adapter_reg.to(accumulation_dtype(adapter_reg))
            total = total + cfg.lambda_adapter * regularizer
        return NeuralStepLoss(total=total, paired=paired, relation=relation, adapter_regularization=regularizer)
