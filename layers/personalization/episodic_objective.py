from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...config import EpisodicObjectiveConfig
from ...structures import EpisodicObjectiveOutput, PersonalizedState
from ..common.norm import accumulation_dtype
from ..common.validation import finite_numbers, floating_tensor, positive_ints
from .objectives import symmetric_retrieval_cross_entropy


Episode = tuple[Tensor, Tensor, Tensor, Tensor]
NormParameters = Mapping[str, tuple[Tensor, Tensor]]


class BidirectionalInfoNCE(nn.Module):
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        finite_numbers(0, False, temperature=temperature)
        self.temperature = temperature

    def _chunked_loss(self, neural: Tensor, visual: Tensor, chunk_size: int) -> Tensor:
        count = neural.size(0)
        targets = torch.arange(count, device=neural.device)
        row_partition = None
        column_losses = []
        diagonal_logits = []
        for start in range(0, count, chunk_size):
            width = min(chunk_size, count - start)
            indices = targets.narrow(0, start, width)
            image_block = visual.narrow(0, start, width)
            logits = (neural @ image_block.T) / self.temperature
            matched = logits.narrow(0, start, width).diagonal()
            diagonal_logits.append(matched)
            column_losses.append(F.cross_entropy(logits.T, indices, reduction='sum'))
            partial_partition = torch.logsumexp(logits, dim=1)
            if row_partition is None:
                row_partition = partial_partition
            else:
                row_partition = torch.logaddexp(row_partition, partial_partition)
        row_loss = (row_partition - torch.cat(diagonal_logits)).sum()
        column_loss = torch.stack(column_losses).sum()
        return (row_loss + column_loss) / (2 * count)

    def forward(
        self,
        neural_embeddings: Tensor,
        visual_embeddings: Tensor,
        *,
        chunk_size: int | None = None,
    ) -> Tensor:
        floating_tensor(neural_embeddings, 'paired neural embeddings', (None, None))
        floating_tensor(visual_embeddings, 'paired visual embeddings', neural_embeddings.shape)
        if neural_embeddings.device != visual_embeddings.device:
            raise ValueError('paired embeddings must share a device')
        if chunk_size is not None:
            positive_ints(chunk_size=chunk_size)
        dtype = torch.promote_types(accumulation_dtype(neural_embeddings), accumulation_dtype(visual_embeddings))
        with torch.autocast(device_type=neural_embeddings.device.type, enabled=False):
            neural = F.normalize(neural_embeddings.to(dtype), dim=-1)
            visual = F.normalize(visual_embeddings.to(dtype), dim=-1)
            if chunk_size is not None and chunk_size < neural.size(0):
                return self._chunked_loss(neural, visual, chunk_size)
            similarity = neural @ visual.T
            return symmetric_retrieval_cross_entropy(similarity, self.temperature)


class FirstOrderMetaBridge:
    @staticmethod
    def _straight_through(source: Tensor, adapted: Tensor, name: str) -> Tensor:
        if not source.is_floating_point() or not adapted.is_floating_point():
            raise TypeError(f'{name} must be floating point')
        if source.shape != adapted.shape or source.device != adapted.device:
            raise ValueError(f'source and adapted {name} must have matching shapes and devices')
        source = source.to(adapted.dtype)
        identity_gradient = source - source.detach()
        return adapted.detach() + identity_gradient

    @classmethod
    def bridge_queries(cls, shared_queries: Tensor, adapted_queries: Tensor) -> Tensor:
        floating_tensor(shared_queries, 'shared visual queries', (None, None))
        return cls._straight_through(shared_queries, adapted_queries, 'visual queries')

    @classmethod
    def bridge_logits(cls, init_logits: Tensor, adapted_logits: Tensor) -> Tensor:
        floating_tensor(init_logits, 'initial mixture logits', (None,))
        return cls._straight_through(init_logits, adapted_logits, 'adapter logits')

    @classmethod
    def bridge_norms(
        cls,
        shared_norms: NormParameters,
        adapted_norms: NormParameters,
    ) -> dict[str, tuple[Tensor, Tensor]]:
        if shared_norms.keys() != adapted_norms.keys():
            raise ValueError('adapted affine keys must match the shared normalization sites')
        result = {}
        for name, (weight, bias) in shared_norms.items():
            floating_tensor(weight, f'{name} source weight', (None,))
            floating_tensor(bias, f'{name} source bias', weight.shape)
            adapted_weight, adapted_bias = adapted_norms[name]
            result[name] = (
                cls._straight_through(weight, adapted_weight, f'{name}.weight'),
                cls._straight_through(bias, adapted_bias, f'{name}.bias'),
            )
        return result


class EpisodicMetaObjective(nn.Module):
    def __init__(self, config: EpisodicObjectiveConfig):
        super().__init__()
        self.config = config
        self.base_contrast = BidirectionalInfoNCE(config.base_temperature)
        self.query_contrast = BidirectionalInfoNCE(config.query_temperature)
        self.bridge = FirstOrderMetaBridge()

    @staticmethod
    def _check_pairs(neural: Tensor, memory: Tensor, name: str) -> None:
        floating_tensor(neural, f'{name} neural signals', (None, None, None))
        floating_tensor(memory, f'{name} visual memories', (neural.size(0), None, None))
        if neural.device != memory.device:
            raise ValueError(f'{name} signals and visual memories must share a device')

    def _query_state(
        self,
        model,
        init_logits: Tensor,
        adapted: PersonalizedState,
    ) -> PersonalizedState:
        queries = self.bridge.bridge_queries(model.visual_readout.shared_queries, adapted.visual_queries)
        logits = self.bridge.bridge_logits(init_logits, adapted.adapter_logits)
        shared_norms = {
            name: (norm.weight, norm.bias)
            for name, norm in model.neural_encoder.named_norm_modules().items()
        }
        norms = self.bridge.bridge_norms(shared_norms, adapted.norm_params)
        weights = model.neural_encoder.adapter_mixture.project_logits(logits)
        return PersonalizedState(queries, logits, weights, norms)

    def _episode(self, model, episode: Episode, chunk_size: int) -> tuple[Tensor, PersonalizedState]:
        if not isinstance(episode, tuple) or len(episode) != 4:
            raise ValueError('each episode must supply support and query neural/memory pairs')
        support_neural, support_memory, query_neural, query_memory = episode
        self._check_pairs(support_neural, support_memory, 'support')
        self._check_pairs(query_neural, query_memory, 'query')
        if support_neural.device != query_neural.device:
            raise ValueError('the two partitions of an episode must share a device')
        if support_neural.size(1) != query_neural.size(1):
            raise ValueError('support and query signals must use the same sensor montage')
        if support_memory.shape[1:] != query_memory.shape[1:]:
            raise ValueError('support and query visual memory layouts must agree')
        if self.config.detach_support_memory:
            support_memory = support_memory.detach()
        if self.config.use_first_order:
            initialized = model.initialize_adapter(support_neural, support_memory)
            adapted = model.personalize(support_neural, support_memory, initialization=initialized)
            query_state = self._query_state(model, initialized.adapter_logits, adapted)
        else:
            adapted = model.personalize(support_neural, support_memory)
            query_state = adapted
        z_e = model.encode_neural(query_neural, query_state.adapter_weights, query_state.norm_params)
        z_i = model.encode_visual(query_memory, query_state.visual_queries)
        return self.query_contrast(z_e, z_i, chunk_size=chunk_size), adapted

    def forward(
        self,
        model,
        source_neural: Tensor,
        source_memory: Tensor,
        episodes: Sequence[Episode],
    ) -> EpisodicObjectiveOutput:
        if not isinstance(episodes, Sequence) or not episodes:
            raise ValueError('provide at least one support/query episode')
        self._check_pairs(source_neural, source_memory, 'source')
        chunk_size = model.config.retrieval.gallery_chunk_size
        base_loss = self.base_contrast(
            model.encode_neural(source_neural),
            model.encode_visual(source_memory),
            chunk_size=chunk_size,
        )
        losses = []
        states = []
        for episode in episodes:
            loss, state = self._episode(model, episode, chunk_size)
            losses.append(loss)
            states.append(state)
        episode_losses = torch.stack(losses)
        episodic_loss = episode_losses.mean()
        total_loss = base_loss + self.config.lambda_epi * episodic_loss
        return EpisodicObjectiveOutput(total_loss, base_loss, episodic_loss, episode_losses, tuple(states))
