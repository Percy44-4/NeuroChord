from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .layers.common.norm import accumulation_dtype
from .layers.common.validation import compatible_tensors, distinct_indices, floating_tensor, positive_ints


@dataclass(frozen=True)
class VisualFeatureTap:
    layer_tokens: tuple[Tensor, ...]
    spatial_shapes: tuple[tuple[int, int], ...]
    selected_layers: tuple[int, ...]

    def __post_init__(self):
        distinct_indices(self.selected_layers)
        if not self.layer_tokens or not len(self.layer_tokens) == len(self.spatial_shapes) == len(self.selected_layers):
            raise ValueError('each tapped layer requires tokens, a grid and a layer index')
        first = self.layer_tokens[0]
        floating_tensor(first, 'patch tokens', (None, None, None))
        for tokens, (height, width) in zip(self.layer_tokens, self.spatial_shapes):
            positive_ints(height=height, width=width)
            floating_tensor(tokens, 'patch tokens', (first.size(0), height * width, first.size(2)))
            compatible_tensors(first, tokens)


@dataclass(frozen=True)
class VisualMemoryBank:
    memory: Tensor
    selected_layers: tuple[int, ...]
    summary_tokens_per_layer: int
    layer_offsets: tuple[int, ...]
    spatial_compression_weights: tuple[Tensor, ...] | None

    def __post_init__(self):
        distinct_indices(self.selected_layers)
        positive_ints(tokens_per_layer=self.summary_tokens_per_layer)
        token_count = len(self.selected_layers) * self.summary_tokens_per_layer
        floating_tensor(self.memory, 'layer-major memory', (None, token_count, None))
        expected = tuple(range(0, token_count + 1, self.summary_tokens_per_layer))
        if self.layer_offsets != expected:
            raise ValueError('memory offsets must delimit the token block for every selected layer')
        if self.spatial_compression_weights is not None:
            if len(self.spatial_compression_weights) != len(self.selected_layers):
                raise ValueError('expected one spatial attention map per selected layer')
            for weights in self.spatial_compression_weights:
                floating_tensor(weights, 'spatial attention', (self.memory.size(0), None, self.summary_tokens_per_layer, None))
                if weights.device != self.memory.device:
                    raise ValueError('spatial attention and memory must share a device')


@dataclass(frozen=True)
class VisualReadoutOutput:
    features: Tensor
    layer_weights: Tensor
    query_attention: Tensor

    def __post_init__(self):
        floating_tensor(self.features, 'query-pooled features', (None, None))
        batch = self.features.size(0)
        floating_tensor(self.layer_weights, 'visual layer weights', (batch, None))
        floating_tensor(self.query_attention, 'query to memory attention', (batch, None, None, None))
        if self.query_attention.size(-1) % self.layer_weights.size(1):
            raise ValueError('every attributed layer must contain a complete memory token block')
        if any(value.device != self.features.device for value in (self.layer_weights, self.query_attention)):
            raise ValueError('features and their attention maps must share a device')

    def layer_mass_shift(self, baseline: VisualReadoutOutput) -> Tensor:
        if self.query_attention.shape != baseline.query_attention.shape:
            raise ValueError('subject and shared readouts must refer to the same queries and memory layout')
        if self.layer_weights.shape != baseline.layer_weights.shape:
            raise ValueError('subject and shared readouts must refer to the same layers')
        if self.layer_weights.device != baseline.layer_weights.device:
            raise ValueError('readout weights must share a device')
        dtype = torch.promote_types(accumulation_dtype(self.layer_weights), accumulation_dtype(baseline.layer_weights))
        return self.layer_weights.to(dtype) - baseline.layer_weights.to(dtype)


@dataclass(frozen=True)
class SupportDiagnosticReport:
    delta: Tensor
    pair_similarities: Tensor
    margins: Tensor
    entropies: Tensor
    top_confuser_indices: Tensor
    top_confuser_similarities: Tensor
    topk_confuser_indices: Tensor
    baseline_top1_rate: Tensor
    modality_gap_norm: Tensor

    def __post_init__(self):
        floating_tensor(self.delta, 'pair diagnostic matrix', (None, None))
        count, width = self.delta.shape
        if width < 8 or (width - 4) % 4:
            raise ValueError('pair diagnostics require four embedding vectors and four scalars')
        for values in (self.pair_similarities, self.margins, self.entropies, self.top_confuser_similarities):
            floating_tensor(values, 'pair statistic', (count,))
        if self.top_confuser_indices.shape != (count,) or self.topk_confuser_indices.ndim != 2:
            raise ValueError('confuser indices require one row per support pair')
        if self.topk_confuser_indices.size(0) != count or self.topk_confuser_indices.size(1) >= count:
            raise ValueError('the confuser set cannot include the matched support item')
        if any(indices.dtype != torch.long for indices in (self.top_confuser_indices, self.topk_confuser_indices)):
            raise TypeError('support confuser indices must use int64')
        floating_tensor(self.baseline_top1_rate, 'support top-one rate', ())
        floating_tensor(self.modality_gap_norm, 'modality centroid gap', ())
        statistics = (
            self.pair_similarities, self.margins, self.entropies,
            self.top_confuser_indices, self.top_confuser_similarities, self.topk_confuser_indices,
            self.baseline_top1_rate, self.modality_gap_norm,
        )
        if any(tensor.device != self.delta.device for tensor in statistics):
            raise ValueError('all support diagnostics must reside on the paired embedding device')

    @property
    def topk_confuser_similarities(self) -> Tensor:
        width = (self.delta.size(1) - 4) // 4
        neural = self.delta.narrow(1, 0, width)
        visual = self.delta.narrow(1, width, width)
        indices = self.topk_confuser_indices
        if indices.size(1) == 0:
            return self.pair_similarities.new_empty(indices.shape)
        confusers = visual.index_select(0, indices.flatten()).reshape(*indices.shape, width)
        dtype = accumulation_dtype(neural)
        return (neural.to(dtype).unsqueeze(1) * confusers.to(dtype)).sum(dim=2)


@dataclass(frozen=True)
class NeuralEncoding:
    embedding: Tensor
    token_attention: Tensor | None
    channel_saliency: Tensor | None

    def __post_init__(self):
        floating_tensor(self.embedding, 'neural embedding', (None, None))
        for name, values in (('token attention', self.token_attention), ('channel saliency', self.channel_saliency)):
            if values is not None:
                floating_tensor(values, name, (self.embedding.size(0), None))
                if values.device != self.embedding.device:
                    raise ValueError(f'{name} must be on the embedding device')


@dataclass(frozen=True)
class AdapterMixtureDiagnostics:
    site_names: tuple[str, ...]
    entropy: Tensor
    effective_basis_count: Tensor
    dominant_basis: Tensor
    frobenius_norm_sq: Tensor

    def __post_init__(self):
        if self.entropy.ndim not in (1, 2) or self.entropy.size(-1) != len(self.site_names):
            raise ValueError('expected one diagnostic per named adapter site, optionally per subject')
        if len(self.site_names) != len(set(self.site_names)):
            raise ValueError('adapter site names must be unique')
        for values in (self.effective_basis_count, self.dominant_basis, self.frobenius_norm_sq):
            if values.shape != self.entropy.shape or values.device != self.entropy.device:
                raise ValueError('all adapter diagnostics must have the same shape and device')
        if self.dominant_basis.dtype != torch.long:
            raise ValueError('dominant basis indices must be int64')

    @property
    def total_frobenius_norm_sq(self) -> Tensor:
        return self.frobenius_norm_sq.sum(dim=-1)


@dataclass(frozen=True)
class RankedCandidates:
    scores: Tensor
    indices: Tensor

    def __post_init__(self):
        floating_tensor(self.scores, 'ranked scores', (None, None))
        if self.indices.shape != self.scores.shape or self.indices.dtype != torch.long:
            raise ValueError('ranked indices must be an int64 matrix with one index per score')
        if self.indices.device != self.scores.device:
            raise ValueError('ranked scores and indices must share a device')


@dataclass
class AdapterInitializationOutput:
    adapter_logits: Tensor
    adapter_weights: Tensor
    subject_context: Tensor
    diagnostic_features: Tensor
    visual_queries: Tensor
    baseline_neural_embeddings: Tensor
    baseline_visual_embeddings: Tensor
    diagnostic_report: SupportDiagnosticReport | None = None

    def __post_init__(self):
        floating_tensor(self.baseline_neural_embeddings, 'baseline neural embeddings', (None, None))
        count, width = self.baseline_neural_embeddings.shape
        floating_tensor(self.baseline_visual_embeddings, 'baseline visual embeddings', (count, width))
        floating_tensor(self.diagnostic_features, 'pair diagnostics', (count, 4 * width + 4))
        floating_tensor(self.subject_context, 'subject context', (None,))
        floating_tensor(self.visual_queries, 'visual queries', (None, None))
        floating_tensor(self.adapter_logits, 'initial adapter logits', (None,))
        floating_tensor(self.adapter_weights, 'initial adapter weights', self.adapter_logits.shape)
        if self.diagnostic_report is not None:
            if self.diagnostic_report.delta.shape != self.diagnostic_features.shape:
                raise ValueError('the support report must describe the pairs used for initialization')
            if self.diagnostic_report.delta.device != self.diagnostic_features.device:
                raise ValueError('the diagnostic report and initializer must share a device')


@dataclass
class PersonalizedState:
    visual_queries: Tensor
    adapter_logits: Tensor
    adapter_weights: Tensor
    norm_params: dict[str, tuple[Tensor, Tensor]]

    def __post_init__(self):
        floating_tensor(self.visual_queries, 'personalized queries', (None, None))
        floating_tensor(self.adapter_logits, 'adapter logits', (None,))
        floating_tensor(self.adapter_weights, 'adapter weights', self.adapter_logits.shape)
        compatible_tensors(self.adapter_logits, self.adapter_weights)
        if self.visual_queries.device != self.adapter_logits.device:
            raise ValueError('subject queries and adapter coefficients must share a device')
        for name, (weight, bias) in self.norm_params.items():
            floating_tensor(weight, f'{name}.weight', (None,))
            floating_tensor(bias, f'{name}.bias', weight.shape)
            compatible_tensors(weight, bias)
            if weight.device != self.visual_queries.device:
                raise ValueError(f'functional affines for {name} are on a different device')

    def to(self, device: torch.device | str) -> PersonalizedState:
        affines = {name: (weight.to(device), bias.to(device)) for name, (weight, bias) in self.norm_params.items()}
        return PersonalizedState(self.visual_queries.to(device), self.adapter_logits.to(device),
                                 self.adapter_weights.to(device), affines)


@dataclass
class RetrievalOutput:
    neural_embeddings: Tensor
    gallery_embeddings: Tensor
    similarity_matrix: Tensor
    ranked_indices: Tensor
    personalized_state: PersonalizedState | None
    logits: Tensor | None = None

    def __post_init__(self):
        floating_tensor(self.neural_embeddings, 'neural retrieval embeddings', (None, None))
        floating_tensor(self.gallery_embeddings, 'gallery retrieval embeddings', (None, self.neural_embeddings.size(-1)))
        shape = (self.neural_embeddings.size(0), self.gallery_embeddings.size(0))
        floating_tensor(self.similarity_matrix, 'cosine similarity matrix', shape)
        if self.ranked_indices.shape != shape or self.ranked_indices.dtype != torch.long:
            raise ValueError('expected one full int64 ranking per neural query')
        if self.logits is not None:
            floating_tensor(self.logits, 'retrieval logits', shape)
            if self.logits.device != self.similarity_matrix.device:
                raise ValueError('retrieval logits and cosines must share a device')
        gallery = self.gallery_embeddings
        if any(value.device != gallery.device for value in (self.similarity_matrix, self.neural_embeddings, self.ranked_indices)):
            raise ValueError('retrieval scores, embeddings and rankings must share a device')

    def topk(self, k: int) -> RankedCandidates:
        positive_ints(k=k)
        if k > self.gallery_embeddings.size(0):
            raise ValueError('k cannot exceed the number of gallery stimuli')
        indices = self.ranked_indices[:, :k]
        scores = self.similarity_matrix.gather(1, indices)
        return RankedCandidates(scores=scores, indices=indices)


@dataclass(frozen=True)
class EpisodicObjectiveOutput:
    total_loss: Tensor
    base_loss: Tensor
    episodic_loss: Tensor
    episode_losses: Tensor
    personalized_states: tuple[PersonalizedState, ...]

    def __post_init__(self):
        floating_tensor(self.episode_losses, 'per-episode query losses', (len(self.personalized_states),))
        for loss in (self.total_loss, self.base_loss, self.episodic_loss):
            floating_tensor(loss, 'objective', ())
            if loss.device != self.episode_losses.device:
                raise ValueError('all episodic losses must share a device')


@dataclass(frozen=True)
class SemanticGeometryReport:
    concept_similarity: Tensor
    category_names: tuple[str, ...]
    category_similarity: Tensor
    intra_category_mean: Tensor
    inter_category_mean: Tensor
    category_separation_margin: Tensor
    off_diagonal_mean: Tensor

    def __post_init__(self):
        floating_tensor(self.concept_similarity, 'concept similarity', (None, None))
        if self.concept_similarity.size(0) != self.concept_similarity.size(1):
            raise ValueError('semantic similarity must compare all concepts to each other')
        categories = len(self.category_names)
        floating_tensor(self.category_similarity, 'category similarity', (categories, categories))
        for statistic in (self.intra_category_mean, self.inter_category_mean,
                          self.category_separation_margin, self.off_diagonal_mean):
            floating_tensor(statistic, 'semantic geometry statistic', ())

    def _groups(self, category_ids: Tensor) -> Tensor:
        if not isinstance(category_ids, Tensor) or category_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError('concept categories must be integer indices')
        if category_ids.shape != (self.concept_similarity.size(0),):
            raise ValueError('one category label is required per concept')
        if category_ids.device != self.concept_similarity.device:
            raise ValueError('category labels must be on the concept matrix device')
        if bool(((category_ids < 0) | (category_ids >= len(self.category_names))).any()):
            raise ValueError('unknown category index in semantic geometry report')
        return category_ids.long()

    def ordered_concept_matrix(self, category_ids: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        labels = self._groups(category_ids)
        order = labels.argsort(stable=True)
        counts = labels.bincount(minlength=len(self.category_names))
        offsets = torch.cat((counts.new_zeros(1), counts.cumsum(dim=0)))
        matrix = self.concept_similarity.index_select(0, order).index_select(1, order)
        return matrix, order, offsets

    def concept_pairs(self, category_ids: Tensor, first: str, second: str) -> Tensor:
        labels = self._groups(category_ids)
        if first not in self.category_names or second not in self.category_names:
            raise ValueError('unknown category in semantic similarity block')
        left = (labels == self.category_names.index(first)).nonzero(as_tuple=True)[0]
        if first == second:
            row, col = torch.triu_indices(left.numel(), left.numel(), offset=1, device=left.device)
            return self.concept_similarity[left[row], left[col]]
        right = (labels == self.category_names.index(second)).nonzero(as_tuple=True)[0]
        block = self.concept_similarity.index_select(0, left).index_select(1, right)
        return block.reshape(-1)

    def compare_shared_geometry(self, reference: SemanticGeometryReport) -> dict[str, Tensor]:
        if self.category_names != reference.category_names:
            raise ValueError('geometry comparisons require identical category ordering')
        current = self.concept_similarity
        previous = reference.concept_similarity
        if current.shape != previous.shape or current.device != previous.device:
            raise ValueError('align both concept matrices to the same stimulus order and device')
        count = current.size(0)
        row, column = torch.triu_indices(count, count, offset=1, device=current.device)
        dtype = torch.promote_types(accumulation_dtype(current), accumulation_dtype(previous))
        subject_pairs = current[row, column].to(dtype)
        reference_pairs = previous[row, column].to(dtype)
        pair_shift = subject_pairs - reference_pairs
        if pair_shift.numel() > 1:
            x = subject_pairs - subject_pairs.mean()
            y = reference_pairs - reference_pairs.mean()
            scale = x.norm() * y.norm()
            concordance = (x * y).sum() / scale.masked_fill(scale == 0, float('nan'))
        else:
            concordance = pair_shift.new_full((), float('nan'))
        return {
            'off_diagonal_concordance': concordance,
            'off_diagonal_rms_shift': pair_shift.square().mean().sqrt(),
            'off_diagonal_mean_shift': self.off_diagonal_mean - reference.off_diagonal_mean,
            'category_similarity_shift': self.category_similarity - reference.category_similarity,
            'intra_category_shift': self.intra_category_mean - reference.intra_category_mean,
            'inter_category_shift': self.inter_category_mean - reference.inter_category_mean,
            'separation_margin_shift': self.category_separation_margin - reference.category_separation_margin,
        }


@dataclass(frozen=True)
class PerturbationSensitivityReport:
    channel_names: tuple[str, ...]
    channel_scores: Tensor
    channel_ci_low: Tensor
    channel_ci_high: Tensor
    window_bounds_ms: tuple[tuple[float, float], ...]
    window_channel_scores: Tensor | None
    regional_scores: dict[str, Tensor]
    baseline_scores: Tensor
    window_regional_scores: dict[str, Tensor] | None = None

    def __post_init__(self):
        channels = len(self.channel_names)
        for statistic in (self.channel_scores, self.channel_ci_low, self.channel_ci_high):
            floating_tensor(statistic, 'sensor sensitivity statistic', (channels,))
        floating_tensor(self.baseline_scores, 'unperturbed matched cosine', (None,))
        for name, score in self.regional_scores.items():
            floating_tensor(score, f'{name} full-interval contribution', ())
        if self.window_regional_scores is not None:
            if self.window_regional_scores.keys() != self.regional_scores.keys():
                raise ValueError('full and windowed region scores must use the same montage')
            for name, scores in self.window_regional_scores.items():
                floating_tensor(scores, f'{name} temporal contributions', (len(self.window_bounds_ms),))
        if self.window_channel_scores is None:
            if self.window_bounds_ms:
                raise ValueError('window boundaries require a temporal perturbation map')
        else:
            floating_tensor(self.window_channel_scores, 'window contributions', (len(self.window_bounds_ms), channels))
            previous = 0.0
            for start, end in self.window_bounds_ms:
                if start != previous or end <= start:
                    raise ValueError('time windows must partition the signal consecutively')
                previous = end

    @property
    def positive_channel_mask(self) -> Tensor:
        return self.channel_ci_low > 0

    @property
    def negative_channel_mask(self) -> Tensor:
        return self.channel_ci_high < 0

    @property
    def occluded_channel_cosines(self) -> Tensor:
        return self.baseline_scores.mean() - self.channel_scores

    @property
    def occluded_window_cosines(self) -> Tensor | None:
        if self.window_channel_scores is None:
            return None
        return self.baseline_scores.mean() - self.window_channel_scores

    def channel_profile(self, channel_name: str) -> dict[str, Tensor]:
        if channel_name not in self.channel_names:
            raise ValueError('requested sensor is not present in this montage')
        index = self.channel_names.index(channel_name)
        profile = {
            'cosine_drop': self.channel_scores[index],
            'ci_low': self.channel_ci_low[index],
            'ci_high': self.channel_ci_high[index],
        }
        if self.window_channel_scores is not None:
            profile['window_drops'] = self.window_channel_scores[:, index]
            profile['window_bounds_ms'] = self.channel_scores.new_tensor(self.window_bounds_ms)
        return profile


def _check_loss_terms(total: Tensor, paired: Tensor, *terms: Tensor) -> None:
    floating_tensor(total, 'calibration loss', ())
    floating_tensor(paired, 'paired retrieval loss', ())
    for value in (paired, *terms):
        floating_tensor(value, 'calibration loss component', ())
        if value.device != total.device:
            raise ValueError('calibration loss components must share a device')


@dataclass(frozen=True)
class VisualStepLoss:
    total: Tensor
    paired: Tensor
    mutual_information: Tensor
    geometry: Tensor

    def __post_init__(self):
        _check_loss_terms(self.total, self.paired, self.mutual_information, self.geometry)


@dataclass(frozen=True)
class NeuralStepLoss:
    total: Tensor
    paired: Tensor
    relation: Tensor
    adapter_regularization: Tensor

    def __post_init__(self):
        _check_loss_terms(self.total, self.paired, self.relation, self.adapter_regularization)


@dataclass(frozen=True)
class CalibrationStepTrace:
    round_index: int
    step_index: int
    phase: str
    loss: VisualStepLoss | NeuralStepLoss
    grad_norm: Tensor

    def __post_init__(self):
        if self.phase == 'visual':
            if not isinstance(self.loss, VisualStepLoss):
                raise ValueError('visual updates require visual objective terms')
        elif self.phase == 'neural':
            if not isinstance(self.loss, NeuralStepLoss):
                raise ValueError('neural updates require neural objective terms')
        else:
            raise ValueError('unknown reciprocal calibration phase')
        floating_tensor(self.grad_norm, 'target gradient norm', ())


@dataclass(frozen=True)
class CalibrationRoundTrace:
    round_index: int
    steps: tuple[CalibrationStepTrace, ...]
    state_delta: dict[str, Tensor]
    neural_relationships: Tensor | None
    visual_relationships: Tensor | None

    def __post_init__(self):
        if any(step.round_index != self.round_index for step in self.steps):
            raise ValueError('optimization steps must belong to the traced round')
        for name, drift in self.state_delta.items():
            floating_tensor(drift, name, ())
        size = None
        for matrix in (self.neural_relationships, self.visual_relationships):
            if matrix is not None:
                floating_tensor(matrix, 'support relationships', (size, size))
                if matrix.size(0) != matrix.size(1):
                    raise ValueError('the teacher must compare the same paired support concepts')
                size = matrix.size(0)

    @property
    def visual_steps(self) -> tuple[CalibrationStepTrace, ...]:
        return tuple(step for step in self.steps if step.phase == 'visual')

    @property
    def neural_steps(self) -> tuple[CalibrationStepTrace, ...]:
        return tuple(step for step in self.steps if step.phase == 'neural')


@dataclass(frozen=True)
class CalibrationTrace:
    rounds: tuple[CalibrationRoundTrace, ...]

    def __post_init__(self):
        if any(index != trace.round_index for index, trace in enumerate(self.rounds)):
            raise ValueError('calibration rounds must be ordered from zero')

    @property
    def steps(self) -> tuple[CalibrationStepTrace, ...]:
        return tuple(step for trace in self.rounds for step in trace.steps)

    def loss_curve(self, phase: str, component: str = 'total') -> Tensor | None:
        components = {
            'visual': ('total', 'paired', 'mutual_information', 'geometry'),
            'neural': ('total', 'paired', 'relation', 'adapter_regularization'),
        }
        if phase not in components or component not in components[phase]:
            raise ValueError('unknown loss component for the selected calibration phase')
        values = [getattr(step.loss, component) for step in self.steps if step.phase == phase]
        return torch.stack(values) if values else None

    def gradient_norm_curve(self, phase: str) -> Tensor | None:
        if phase not in ('visual', 'neural'):
            raise ValueError('gradient history requires a visual or neural phase')
        norms = [step.grad_norm for step in self.steps if step.phase == phase]
        return torch.stack(norms) if norms else None

    def drift_curves(self) -> dict[str, Tensor]:
        if not self.rounds:
            return {}
        names = self.rounds[0].state_delta.keys()
        return {
            name: torch.stack([trace.state_delta[name] for trace in self.rounds])
            for name in names
        }
