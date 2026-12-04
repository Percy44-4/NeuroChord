from __future__ import annotations

from collections.abc import Mapping

from torch import Tensor, nn

from ...config import NeuralEncoderConfig
from ...layers.common.norm import functional_layer_norm
from ...structures import AdapterMixtureDiagnostics, NeuralEncoding
from ..adapters.mixture import AdapterBasisMixture
from ..adapters.norm_registry import FunctionalNormRegistry
from .channel_topology import ChannelTopologyEmbedding
from .pooling import AttentiveNeuralPooler
from .spatio_temporal import SpatioTemporalTokenizer
from .transformer import NeuralTransformerStack


class NeuralEncoder(nn.Module):
    def __init__(self, config: NeuralEncoderConfig):
        super().__init__()
        self.channel_topology = ChannelTopologyEmbedding(config.modality, config.num_channels, config.embed_dim)
        self.tokenizer = SpatioTemporalTokenizer(config)
        self.blocks = NeuralTransformerStack(config)
        self.adapter_mixture = AdapterBasisMixture(config.adapter_num_bases, self.blocks.site_names)
        self.final_norm = nn.LayerNorm(config.embed_dim, eps=config.norm_eps)
        self.pooler = AttentiveNeuralPooler(config)
        self.eeg_projection = nn.Linear(config.embed_dim, config.embed_dim)
        self.proj_norm = nn.LayerNorm(config.embed_dim, eps=config.norm_eps)

    @property
    def norm_registry(self) -> FunctionalNormRegistry:
        return FunctionalNormRegistry(self)

    def named_norm_modules(self) -> dict[str, nn.LayerNorm]:
        return self.norm_registry.named_norm_modules()

    def clone_norm_affine_params(self) -> dict[str, tuple[Tensor, Tensor]]:
        return self.norm_registry.clone_affine_params()

    @property
    def has_adapters(self) -> bool:
        return self.blocks.has_adapters

    def adapter_frobenius_norm_sq(self, adapter_weights) -> Tensor:
        return self.blocks.adapter_frobenius_norm_sq(adapter_weights)

    def adapter_diagnostics(self, weights: Tensor | Mapping[str, Tensor]) -> AdapterMixtureDiagnostics:
        return self.adapter_mixture.diagnostics(self.blocks.adapter_sites(), weights)

    def _encode_weighted_tokens(self, signal: Tensor, adapter_weights, norm_params) -> Tensor:
        if adapter_weights is not None:
            self.adapter_mixture.validate_weights(adapter_weights)
        if norm_params is not None:
            self.norm_registry.validate_affine_params(norm_params)
        tokens = self.tokenizer(signal, norm_params)
        tokens = self.blocks(tokens, adapter_weights, norm_params)
        return functional_layer_norm(tokens, self.final_norm, norm_params, 'final_norm')

    def encode_tokens(self, neural_signal: Tensor, adapter_weights=None, norm_params=None) -> Tensor:
        return self._encode_weighted_tokens(self.channel_topology(neural_signal), adapter_weights, norm_params)

    def forward(self, neural_signal: Tensor, adapter_weights=None, norm_params=None, *, return_token_weights=False,
                return_channel_saliency=False, channel_top_k: int | None = None) -> Tensor | NeuralEncoding:
        channels = None
        if return_channel_saliency or channel_top_k is not None:
            channels = self.channel_topology.channel_weights(neural_signal)
            if channel_top_k is not None:
                channels = self.pooler.sparse_channel_saliency(channels, channel_top_k)
            gain = channels.to(neural_signal) * neural_signal.size(1)
            tokens = self._encode_weighted_tokens(neural_signal * gain.unsqueeze(-1), adapter_weights, norm_params)
        else:
            tokens = self.encode_tokens(neural_signal, adapter_weights, norm_params)
        result = self.pooler(tokens, norm_params, return_token_weights=return_token_weights)
        if return_token_weights:
            pooled, attention = result
        else:
            pooled, attention = result, None
        embedding = functional_layer_norm(self.eeg_projection(pooled), self.proj_norm, norm_params, 'proj_norm')
        if return_token_weights or return_channel_saliency:
            return NeuralEncoding(embedding=embedding, token_attention=attention,
                                  channel_saliency=channels if return_channel_saliency else None)
        return embedding
