from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields, replace

import torch
from torch import Tensor, nn

from ...backbones.adapters.mixture import AdapterBasisMixture
from ...config import ReciprocalCalibrationConfig
from ...structures import (
    AdapterInitializationOutput, CalibrationRoundTrace, CalibrationStepTrace, CalibrationTrace,
    NeuralStepLoss, PersonalizedState, VisualStepLoss,
)
from ..common.validation import floating_tensor
from .objectives import ReciprocalObjectiveSuite, _gram, relationship_distribution
from .state_isolation import (
    SubjectStateManager, build_personalized_state, detach_norm_params, freeze_source_modules, resolve_source_roots,
)


NormAffines = dict[str, tuple[Tensor, Tensor]]
EncodeVisual = Callable[[Tensor, Tensor], Tensor]
EncodeNeural = Callable[[Tensor, Tensor, NormAffines], Tensor]
StepHistory = list[CalibrationStepTrace] | None


@dataclass
class _TargetUpdates:
    queries: Tensor
    logits: Tensor
    norms: NormAffines
    visual_optimizer: torch.optim.AdamW | None
    neural_optimizer: torch.optim.AdamW | None

    def state(self, *, copy: bool) -> PersonalizedState:
        return build_personalized_state(self.queries, self.logits, self.norms, copy=copy)


class ReciprocalCalibrator(nn.Module):
    def __init__(self, config: ReciprocalCalibrationConfig):
        super().__init__()
        self.config = config
        self.objectives = ReciprocalObjectiveSuite(config)

    def _prepare_targets(
        self, init_output: AdapterInitializationOutput, neural_encoder: nn.Module,
    ) -> _TargetUpdates:
        cfg = self.config
        visual_active = cfg.num_rounds > 0 and cfg.enable_visual_calibration and cfg.visual_steps > 0
        neural_active = cfg.num_rounds > 0 and cfg.enable_neural_calibration and cfg.neural_steps > 0
        queries, logits, norms = SubjectStateManager.clone_target_leaves(
            init_output, neural_encoder, train_visual=visual_active, train_neural=neural_active,
        )
        visual_optimizer = None
        if visual_active:
            visual_optimizer = torch.optim.AdamW([queries], lr=cfg.visual_lr, weight_decay=cfg.weight_decay)
        groups = []
        if logits.requires_grad:
            groups.append({'params': [logits], 'lr': cfg.adapter_lr})
        if neural_active and norms:
            affine_leaves = [parameter for pair in norms.values() for parameter in pair]
            groups.append({'params': affine_leaves, 'lr': cfg.norm_lr})
        neural_optimizer = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay) if groups else None
        return _TargetUpdates(queries, logits, norms, visual_optimizer, neural_optimizer)

    def _update(
        self,
        loss: VisualStepLoss | NeuralStepLoss,
        optimizer: torch.optim.AdamW,
        leaves: tuple[Tensor, ...],
        steps: StepHistory,
        round_index: int,
        step_index: int,
        phase: str,
    ) -> None:
        optimizer.zero_grad(set_to_none=True)
        gradients = torch.autograd.grad(loss.total, leaves, allow_unused=True)
        for parameter, gradient in zip(leaves, gradients):
            parameter.grad = gradient
        if self.config.max_grad_norm is not None:
            grad_norm = nn.utils.clip_grad_norm_(leaves, self.config.max_grad_norm)
        elif steps is not None:
            norms = [gradient.norm() for gradient in gradients if gradient is not None]
            grad_norm = torch.stack(norms).norm() if norms else loss.total.new_zeros(())
        if steps is not None:
            values = {field.name: getattr(loss, field.name).detach() for field in fields(loss)}
            step = CalibrationStepTrace(
                round_index=round_index,
                step_index=step_index,
                phase=phase,
                loss=replace(loss, **values),
                grad_norm=grad_norm.detach(),
            )
            steps.append(step)
        optimizer.step()

    def _visual_phase(
        self,
        targets: _TargetUpdates,
        signal: Tensor,
        memory: Tensor,
        encode_visual: EncodeVisual,
        encode_neural: EncodeNeural,
        anchor: Tensor | None,
        steps: StepHistory,
        round_index: int,
    ) -> Tensor | None:
        if targets.visual_optimizer is None:
            return None
        cfg = self.config
        with torch.no_grad():
            fixed_weights = AdapterBasisMixture.project_logits(targets.logits)
            fixed_neural = encode_neural(signal, fixed_weights, detach_norm_params(targets.norms))
            teacher = None
            if cfg.enable_mi_loss:
                previous_visual = encode_visual(memory, targets.queries.detach())
                teacher = relationship_distribution(_gram(fixed_neural, previous_visual), cfg.relation_temperature)
        for step in range(cfg.visual_steps):
            visual = encode_visual(memory, targets.queries)
            loss = self.objectives.visual_objective(fixed_neural, visual, teacher, anchor)
            self._update(loss, targets.visual_optimizer, (targets.queries,), steps, round_index, step, 'visual')
        return teacher if steps is not None else None

    def _neural_phase(
        self,
        targets: _TargetUpdates,
        signal: Tensor,
        memory: Tensor,
        encode_visual: EncodeVisual,
        encode_neural: EncodeNeural,
        neural_encoder: nn.Module,
        steps: StepHistory,
        round_index: int,
    ) -> Tensor | None:
        optimizer = targets.neural_optimizer
        if optimizer is None:
            return None
        cfg = self.config
        with torch.no_grad():
            fixed_visual = encode_visual(memory, targets.queries.detach())
            teacher = None
            if cfg.enable_relation_transfer:
                teacher = relationship_distribution(_gram(fixed_visual, fixed_visual), cfg.relation_temperature)
        leaves = tuple(parameter for group in optimizer.param_groups for parameter in group['params'])
        for step in range(cfg.neural_steps):
            weights = AdapterBasisMixture.project_logits(targets.logits)
            neural = encode_neural(signal, weights, targets.norms)
            regularizer = None
            if targets.logits.requires_grad and cfg.enable_adapter_reg:
                regularizer = neural_encoder.adapter_frobenius_norm_sq(weights)
            loss = self.objectives.neural_objective(neural, fixed_visual, teacher, regularizer)
            self._update(loss, optimizer, leaves, steps, round_index, step, 'neural')
        return teacher if steps is not None else None

    @staticmethod
    def _check_support(
        support_neural: Tensor,
        support_memory: Tensor,
        init_output: AdapterInitializationOutput,
        z_i0: Tensor,
    ) -> None:
        floating_tensor(support_neural, 'calibration neural support', (None, None, None))
        count = support_neural.size(0)
        floating_tensor(support_memory, 'calibration visual support', (count, None, init_output.visual_queries.size(1)))
        floating_tensor(z_i0, 'baseline retrieval targets', (count, init_output.baseline_neural_embeddings.size(1)))
        if init_output.baseline_neural_embeddings.size(0) != count:
            raise ValueError('initialization and calibration must use the same number of support pairs')
        if any(x.device != support_neural.device for x in (support_memory, z_i0, init_output.visual_queries,
                                                           init_output.adapter_logits)):
            raise ValueError('calibration inputs must share a device')

    @staticmethod
    def _fixed_support(tensor: Tensor) -> Tensor:
        fixed = tensor.detach()
        return fixed.clone() if fixed.is_inference() else fixed

    @torch.inference_mode(False)
    def calibrate(
        self,
        support_neural: Tensor,
        support_memory: Tensor,
        init_output: AdapterInitializationOutput,
        encode_visual_fn: EncodeVisual,
        encode_neural_fn: EncodeNeural,
        neural_encoder: nn.Module,
        z_i0: Tensor,
        *,
        source_module: nn.Module | None = None,
        return_trace: bool = False,
    ) -> PersonalizedState | tuple[PersonalizedState, CalibrationTrace]:
        self._check_support(support_neural, support_memory, init_output, z_i0)
        targets = self._prepare_targets(init_output, neural_encoder)
        active = targets.visual_optimizer is not None or targets.neural_optimizer is not None
        if not self.config.num_rounds or (not active and not return_trace):
            state = targets.state(copy=False)
            return (state, CalibrationTrace(rounds=())) if return_trace else state

        roots = resolve_source_roots(neural_encoder, encode_visual_fn, encode_neural_fn, source_module) if active else ()
        signal = self._fixed_support(support_neural)
        memory = self._fixed_support(support_memory)
        anchor = None
        if targets.visual_optimizer is not None and self.config.enable_geo_loss:
            baseline = z_i0.detach()
            anchor = _gram(baseline, baseline)

        rounds = [] if return_trace else None
        previous_state = targets.state(copy=True) if return_trace else None
        with freeze_source_modules(roots), torch.enable_grad():
            for round_index in range(self.config.num_rounds):
                steps = [] if return_trace else None
                teacher_e = self._visual_phase(targets, signal, memory, encode_visual_fn, encode_neural_fn,
                                               anchor, steps, round_index)
                teacher_v = self._neural_phase(targets, signal, memory, encode_visual_fn, encode_neural_fn,
                                               neural_encoder, steps, round_index)
                if rounds is not None:
                    current_state = targets.state(copy=True)
                    delta = SubjectStateManager.state_delta_summary(previous_state, current_state)
                    trace = CalibrationRoundTrace(
                        round_index=round_index,
                        steps=tuple(steps),
                        state_delta=delta,
                        neural_relationships=teacher_e,
                        visual_relationships=teacher_v,
                    )
                    rounds.append(trace)
                    previous_state = current_state
        if rounds is not None:
            return previous_state, CalibrationTrace(rounds=tuple(rounds))
        return targets.state(copy=False)
