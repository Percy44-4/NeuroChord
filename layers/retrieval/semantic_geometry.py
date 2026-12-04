from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from ...heads.scoring import CosineSimilarityScorer
from ...structures import SemanticGeometryReport
from ..common.validation import booleans, floating_tensor


class SemanticGeometryAnalyzer(nn.Module):
    def __init__(self, category_names: Sequence[str]):
        super().__init__()
        if isinstance(category_names, str):
            raise TypeError('expected a sequence of category names')
        self.category_names = tuple(category_names)
        if not self.category_names or any(not isinstance(name, str) or not name.strip() for name in self.category_names):
            raise ValueError('categories must have nonempty names')
        if len(set(self.category_names)) != len(self.category_names):
            raise ValueError('category names must be unique')
        self.scorer = CosineSimilarityScorer()

    @staticmethod
    def _pair_mean(totals: Tensor, counts: Tensor) -> Tensor:
        return totals / counts.to(totals.dtype).masked_fill(counts == 0, float('nan'))

    @torch.no_grad()
    def pairwise_cosine_matrix(self, embeddings: Tensor, exclude_diagonal: bool = True) -> Tensor:
        booleans(exclude_diagonal=exclude_diagonal)
        similarities = self.scorer(embeddings, embeddings)
        if exclude_diagonal:
            similarities.fill_diagonal_(float('nan'))
        return similarities

    @torch.no_grad()
    def analyze(self, embeddings: Tensor, category_ids: Tensor) -> SemanticGeometryReport:
        floating_tensor(embeddings, 'concept embeddings', (None, None))
        if not isinstance(category_ids, Tensor) or category_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError('category_ids must contain integer indices into category_names')
        if category_ids.shape != (embeddings.size(0),) or category_ids.device != embeddings.device:
            raise ValueError('expected one category index per concept on the embedding device')
        size = len(self.category_names)
        if bool(((category_ids < 0) | (category_ids >= size)).any()):
            raise ValueError('category index is out of range')
        labels = category_ids.long()
        similarities = self.pairwise_cosine_matrix(embeddings, exclude_diagonal=False)
        similarities.fill_diagonal_(0)
        totals = similarities.new_zeros((size, size))
        block_size = self.scorer.gallery_chunk_size
        for start in range(0, embeddings.size(0), block_size):
            rows = similarities[start:start + block_size]
            by_category = rows.new_zeros((rows.size(0), size))
            by_category.index_add_(1, labels, rows)
            totals.index_add_(0, labels[start:start + rows.size(0)], by_category)
        similarities.fill_diagonal_(float('nan'))

        counts = torch.bincount(labels, minlength=size)
        pairs = counts.unsqueeze(1) * counts.unsqueeze(0)
        pairs.diagonal().sub_(counts)
        category_similarity = self._pair_mean(totals, pairs)
        different = ~torch.eye(size, dtype=torch.bool, device=labels.device)
        intra = self._pair_mean(totals.diagonal().sum(), pairs.diagonal().sum())
        inter = self._pair_mean(totals[different].sum(), pairs[different].sum())
        overall = self._pair_mean(totals.sum(), pairs.sum())
        return SemanticGeometryReport(concept_similarity=similarities, category_names=self.category_names,
                                      category_similarity=category_similarity, intra_category_mean=intra,
                                      inter_category_mean=inter, category_separation_margin=intra - inter,
                                      off_diagonal_mean=overall)
