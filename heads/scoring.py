from __future__ import annotations

from collections.abc import Iterable, Iterator

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..layers.common.norm import accumulation_dtype
from ..layers.common.validation import finite_numbers, floating_tensor, positive_ints
from ..structures import RankedCandidates


class CosineSimilarityScorer(nn.Module):
    def __init__(self, gallery_chunk_size: int = 256):
        super().__init__()
        positive_ints(gallery_chunk_size=gallery_chunk_size)
        self.gallery_chunk_size = gallery_chunk_size

    def iter_scores(self, queries: Tensor, gallery: Tensor) -> Iterator[tuple[int, Tensor]]:
        floating_tensor(queries, 'query embeddings', (None, None))
        floating_tensor(gallery, 'gallery embeddings', (None, queries.size(1)))
        if queries.device != gallery.device:
            raise ValueError('neural and gallery embeddings must share a device')
        dtype = torch.promote_types(accumulation_dtype(queries), accumulation_dtype(gallery))
        queries = F.normalize(queries.to(dtype), dim=-1)
        for start in range(0, gallery.size(0), self.gallery_chunk_size):
            chunk = gallery.narrow(0, start, min(self.gallery_chunk_size, gallery.size(0) - start))
            with torch.autocast(device_type=queries.device.type, enabled=False):
                scores = queries @ F.normalize(chunk.to(dtype), dim=-1).T
            yield start, scores

    def forward(self, queries: Tensor, gallery: Tensor) -> Tensor:
        blocks = self.iter_scores(queries, gallery)
        _, first = next(blocks)
        if first.size(1) == gallery.size(0):
            return first
        matrix = first.new_empty((first.size(0), gallery.size(0)))
        matrix[:, :first.size(1)] = first
        for offset, scores in blocks:
            matrix[:, offset:offset + scores.size(1)] = scores
        return matrix


class TemperatureScaledLogits(nn.Module):
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        finite_numbers(0, False, temperature=temperature)
        self.temperature = temperature

    def forward(self, similarities: Tensor) -> Tensor:
        floating_tensor(similarities, 'similarities', (None, None))
        return similarities.to(accumulation_dtype(similarities)) / self.temperature


class TopKRanker(nn.Module):
    def ranked_indices(self, scores: Tensor, k: int | None = None) -> Tensor:
        floating_tensor(scores, 'retrieval scores', (None, None))
        if k is None:
            k = scores.size(1)
        if type(k) is not int or not 1 <= k <= scores.size(1):
            raise ValueError('k must be between one and the gallery size')
        return scores.argsort(dim=-1, descending=True, stable=True)[:, :k]

    def forward(self, scores: Tensor, k: int | None = None) -> RankedCandidates:
        order = self.ranked_indices(scores, k)
        return RankedCandidates(scores=scores.gather(1, order), indices=order)

    def rank_gallery(self, scorer: CosineSimilarityScorer, queries: Tensor, gallery: Tensor, k: int) -> RankedCandidates:
        return self.rank_chunks(scorer.iter_scores(queries, gallery), gallery.size(0), k)

    def rank_chunks(self, chunks: Iterable[tuple[int, Tensor]], gallery_size: int, k: int) -> RankedCandidates:
        if type(k) is not int or not 1 <= k <= gallery_size:
            raise ValueError('k must be between one and the gallery size')
        best = None
        processed = 0
        for offset, chunk in chunks:
            floating_tensor(chunk, 'score chunk', (None if best is None else best.scores.size(0), None))
            if offset != processed or offset + chunk.size(1) > gallery_size:
                raise ValueError('gallery chunks must be contiguous and ordered by gallery index')
            processed += chunk.size(1)
            indices = torch.arange(offset, offset + chunk.size(1), device=chunk.device).expand(chunk.size(0), -1)
            if best is not None:
                chunk = torch.cat((best.scores, chunk), dim=-1)
                indices = torch.cat((best.indices, indices), dim=-1)
            selected = self(chunk, min(k, chunk.size(1)))
            best = RankedCandidates(selected.scores, indices.gather(1, selected.indices))
        if best is None or processed != gallery_size:
            raise ValueError('score chunks did not cover the configured gallery')
        return best
