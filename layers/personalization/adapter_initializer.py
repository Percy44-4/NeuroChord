from __future__ import annotations

from torch import Tensor, nn

from ...backbones.adapters.mixture import AdapterBasisMixture
from ...config import AdapterInitializerConfig
from ...structures import AdapterInitializationOutput
from ..common.validation import floating_tensor, positive_ints
from .diagnostics import PairDiagnosticsBuilder
from .set_encoder import PermutationInvariantSetEncoder, _SetFeatureDropout


class FewShotAdapterInitializer(nn.Module):
    def __init__(self, feature_dim: int, num_bases: int, config: AdapterInitializerConfig):
        super().__init__()
        positive_ints(feature_dim=feature_dim, num_bases=num_bases)
        self.config = config
        self.feature_dim = feature_dim
        self.diagnostics = PairDiagnosticsBuilder(temperature=config.diagnostic_temperature,
                                                  top_k_confusers=config.top_k_confusers)
        width = config.hidden_dim
        self.diagnostic_encoder = nn.Sequential(nn.Linear(4 * feature_dim + 4, width), nn.LayerNorm(width),
                                                nn.GELU(), _SetFeatureDropout(config.dropout), nn.Linear(width, width),
                                                nn.LayerNorm(width))
        self.set_encoder = PermutationInvariantSetEncoder(width, config.set_num_layers, config.set_num_heads,
                                                         config.dropout, config.use_induced_set_attention,
                                                         config.num_inducing_points)
        self.coefficient_generator = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Dropout(config.dropout),
                                                   nn.Linear(width, num_bases))
        self.mixture = AdapterBasisMixture(num_bases)

    def forward(self, z_e0: Tensor, z_i0: Tensor, shared_queries: Tensor, *,
                return_report: bool = False) -> AdapterInitializationOutput:
        floating_tensor(z_e0, 'baseline neural embeddings', (None, self.feature_dim))
        floating_tensor(shared_queries, 'shared visual queries', (None, None))
        if shared_queries.device != z_e0.device:
            raise ValueError('shared queries and support embeddings must share a device')
        report = self.diagnostics.analyze(z_e0, z_i0) if return_report else None
        delta = self.diagnostics(z_e0, z_i0) if report is None else report.delta
        if self.config.enable_adapter_init:
            context = self.set_encoder(self.diagnostic_encoder(delta))
            logits = self.coefficient_generator(context)
        else:
            context = delta.new_zeros((self.config.hidden_dim,))
            logits = delta.new_zeros((self.mixture.num_bases,))
        return AdapterInitializationOutput(
            adapter_logits=logits, adapter_weights=self.mixture(logits), subject_context=context,
            diagnostic_features=delta, visual_queries=shared_queries.detach().clone(),
            baseline_neural_embeddings=z_e0, baseline_visual_embeddings=z_i0, diagnostic_report=report,
        )
