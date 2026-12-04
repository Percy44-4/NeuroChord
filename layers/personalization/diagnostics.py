from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from ...structures import SupportDiagnosticReport
from ..common.norm import accumulation_dtype
from ..common.validation import finite_numbers, floating_tensor, positive_ints


class PairDiagnosticsBuilder(nn.Module):
    def __init__(self, temperature: float = 0.07, eps: float = 1e-8, top_k_confusers: int = 5):
        super().__init__()
        finite_numbers(0, False, temperature=temperature, eps=eps)
        positive_ints(top_k_confusers=top_k_confusers)
        self.temperature = temperature
        self.eps = eps
        self.top_k_confusers = top_k_confusers

    @staticmethod
    def _strongest_confuser(candidates: Tensor, visual: Tensor) -> tuple[Tensor, Tensor]:
        best, indices = candidates.max(dim=1)
        tied = candidates == best.unsqueeze(1)
        ambiguous = tied.sum(dim=1) > 1
        if bool(ambiguous.any()):
            rows = ambiguous.nonzero(as_tuple=True)[0]
            eligible = tied.index_select(0, rows)
            pool = eligible.any(dim=0).nonzero(as_tuple=True)[0]
            signatures = visual.index_select(0, pool).detach()
            distinct, canonical = torch.unique(signatures, dim=0, sorted=True, return_inverse=True)
            ranks = canonical.expand(rows.numel(), -1)
            ranks = ranks.masked_fill(~eligible.index_select(1, pool), distinct.size(0))
            choices = pool.index_select(0, ranks.argmin(dim=1))
            indices = indices.index_copy(0, rows, choices)
        return candidates.gather(1, indices.unsqueeze(1)).squeeze(1), indices

    def _diagnose(self, z_e0: Tensor, z_i0: Tensor, report: bool):
        floating_tensor(z_e0, 'baseline neural embeddings', (None, None))
        floating_tensor(z_i0, 'baseline visual embeddings', z_e0.shape)
        if z_e0.device != z_i0.device:
            raise ValueError('paired embeddings must share a device')
        count = z_e0.size(0)
        with torch.autocast(device_type=z_e0.device.type, enabled=False):
            dtype = torch.promote_types(accumulation_dtype(z_e0), accumulation_dtype(z_i0))
            neural, visual = z_e0.to(dtype), z_i0.to(dtype)
            similarity = neural @ visual.T
            paired = similarity.diagonal()
            if count == 1:
                conf_visual, conf_sim = z_i0, paired
                margin, entropy = torch.zeros_like(paired), torch.zeros_like(paired)
                conf_idx = torch.full_like(paired, -1, dtype=torch.long)
            else:
                candidates = similarity.masked_fill(torch.eye(count, device=paired.device, dtype=torch.bool), -math.inf)
                conf_sim, conf_idx = self._strongest_confuser(candidates, visual)
                conf_visual = z_i0.index_select(0, conf_idx)
                margin = paired - conf_sim
                probabilities = (similarity / self.temperature).softmax(dim=1)
                entropy = -(probabilities * probabilities.clamp_min(self.eps).log()).sum(dim=1) / math.log(count)
            scalars = torch.stack((paired, margin, entropy, conf_sim), dim=1)
            delta = torch.cat((z_e0, z_i0, z_e0 - z_i0, conf_visual, scalars), dim=1).to(z_e0.dtype)
            if not report:
                return delta
            k = min(self.top_k_confusers, count - 1)
            if k:
                others = candidates.scatter(1, conf_idx.unsqueeze(1), -math.inf)
                ranked = others.argsort(dim=1, descending=True, stable=True)
                topk = torch.cat((conf_idx.unsqueeze(1), ranked[:, :k - 1]), dim=1)
            else:
                topk = conf_idx.new_empty((count, 0))
            labels = torch.arange(count, device=paired.device)
            return SupportDiagnosticReport(
                delta=delta, pair_similarities=paired, margins=margin, entropies=entropy,
                top_confuser_indices=conf_idx, top_confuser_similarities=conf_sim, topk_confuser_indices=topk,
                baseline_top1_rate=similarity.argmax(dim=1).eq(labels).float().mean(),
                modality_gap_norm=(neural.mean(dim=0) - visual.mean(dim=0)).norm(),
            )

    def forward(self, z_e0: Tensor, z_i0: Tensor) -> Tensor:
        return self._diagnose(z_e0, z_i0, False)

    def analyze(self, z_e0: Tensor, z_i0: Tensor) -> SupportDiagnosticReport:
        return self._diagnose(z_e0, z_i0, True)
