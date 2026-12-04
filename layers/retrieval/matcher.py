from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Iterator, Sequence

import torch
from torch import Tensor, nn

from ...config import RetrievalHeadConfig
from ...heads.scoring import CosineSimilarityScorer, TemperatureScaledLogits, TopKRanker
from ...structures import PersonalizedState, RankedCandidates, RetrievalOutput
from ..common.validation import floating_tensor, positive_ints
from ..visual.memory_cache import VisualMemoryCache


class ZeroShotRetriever(nn.Module):
    def __init__(self, config: RetrievalHeadConfig, cache: VisualMemoryCache | None = None):
        super().__init__()
        self.cache = cache
        self.scorer = CosineSimilarityScorer(config.gallery_chunk_size)
        self.logit_scaler = TemperatureScaledLogits(config.similarity_temperature)
        self.ranker = TopKRanker()

    def retrieve(self, neural_embeddings: Tensor, gallery_embeddings: Tensor,
                 state: PersonalizedState | None = None) -> RetrievalOutput:
        similarity = self.scorer(neural_embeddings, gallery_embeddings)
        return RetrievalOutput(neural_embeddings=neural_embeddings, gallery_embeddings=gallery_embeddings,
                               similarity_matrix=similarity, ranked_indices=self.ranker.ranked_indices(similarity),
                               personalized_state=state, logits=self.logit_scaler(similarity))

    def retrieve_cached(self, neural_embeddings: Tensor, encode_gallery_fn: Callable[[Tensor, Tensor | None], Tensor], *,
                        subject_key: Hashable | None = None, state: PersonalizedState | None = None,
                        visual_queries: Tensor | None = None) -> RetrievalOutput:
        if self.cache is None:
            raise RuntimeError('cached retrieval requires a visual memory cache')
        if visual_queries is None and state is not None:
            visual_queries = state.visual_queries
        chunk_size = self.scorer.gallery_chunk_size
        if self.training or subject_key is None:
            embeddings = self.cache.encode_gallery(encode_gallery_fn, visual_queries, chunk_size=chunk_size)
        else:
            embeddings = self.cache.get_or_compute_subject_embeddings(
                subject_key, encode_gallery_fn, visual_queries, chunk_size=chunk_size,
            )
        return self.retrieve(neural_embeddings, embeddings, state)

    def retrieve_topk(
        self,
        neural_embeddings: Tensor,
        gallery_chunks: Tensor | Iterable[Tensor | tuple[int, Tensor]],
        k: int,
        *,
        gallery_size: int | None = None,
    ) -> RankedCandidates:
        if isinstance(gallery_chunks, Tensor):
            floating_tensor(neural_embeddings, 'query embeddings', (None, None))
            floating_tensor(gallery_chunks, 'gallery embeddings', (None, neural_embeddings.size(1)))
            if gallery_size is not None and gallery_size != gallery_chunks.size(0):
                raise ValueError('declared gallery size differs from the embedding table')
            return self.ranker.rank_gallery(self.scorer, neural_embeddings, gallery_chunks, k)
        if gallery_size is None:
            raise ValueError('streamed top-k retrieval requires the total gallery size')
        positive_ints(gallery_size=gallery_size)

        def score_chunks() -> Iterator[tuple[int, Tensor]]:
            offset = 0
            for item in gallery_chunks:
                if isinstance(item, tuple):
                    start, embeddings = item
                    if type(start) is not int or start != offset:
                        raise ValueError('embedding chunks must use consecutive gallery offsets')
                else:
                    embeddings = item
                for local_offset, scores in self.scorer.iter_scores(neural_embeddings, embeddings):
                    yield offset + local_offset, scores
                offset += embeddings.size(0)

        return self.ranker.rank_chunks(score_chunks(), gallery_size, k)

    @staticmethod
    def _targets(similarity: Tensor, target_indices: Tensor) -> Tensor:
        floating_tensor(similarity, 'retrieval similarity', (None, None))
        if not isinstance(target_indices, Tensor) or target_indices.dtype not in (torch.int32, torch.int64):
            raise TypeError('target_indices must be integer gallery indices')
        if target_indices.shape != (similarity.size(0),) or target_indices.device != similarity.device:
            raise ValueError('expected one gallery index per query on the similarity device')
        if bool(((target_indices < 0) | (target_indices >= similarity.size(1))).any()):
            raise ValueError('target gallery index is out of range')
        return target_indices.long().unsqueeze(1)

    def _columns(self, similarity: Tensor) -> Iterator[tuple[Tensor, Tensor]]:
        offset = 0
        for block in similarity.split(self.scorer.gallery_chunk_size, dim=1):
            columns = torch.arange(offset, offset + block.size(1), device=block.device)
            yield columns, block
            offset += block.size(1)

    def rank_positions(self, similarity: Tensor, target_indices: Tensor) -> Tensor:
        targets = self._targets(similarity, target_indices)
        target_scores = similarity.gather(1, targets)
        ranks = torch.ones_like(targets[:, 0])
        for columns, block in self._columns(similarity):
            earlier_ties = (block == target_scores) & (columns < targets)
            ranks += ((block > target_scores) | earlier_ties).sum(dim=1)
        return ranks

    def hit_rates(self, similarity: Tensor, target_indices: Tensor, ks: Sequence[int] = (1, 5)) -> dict[int, Tensor]:
        ranks = self.rank_positions(similarity, target_indices)
        rates = {}
        for k in ks:
            positive_ints(k=k)
            rates[k] = (ranks <= k).float().mean()
        return rates

    def retrieval_margins(self, similarity: Tensor, target_indices: Tensor) -> Tensor:
        targets = self._targets(similarity, target_indices)
        matched = similarity.gather(1, targets).squeeze(1)
        if similarity.size(1) == 1:
            return torch.full_like(matched, float('nan'))
        strongest = torch.full_like(matched, -float('inf'))
        for columns, block in self._columns(similarity):
            alternatives = block.masked_fill(columns == targets, -float('inf'))
            strongest = torch.maximum(strongest, alternatives.amax(dim=1))
        return matched - strongest
