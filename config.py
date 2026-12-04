from __future__ import annotations

from dataclasses import dataclass, field

from .layers.common.validation import (
    attention_dimensions, booleans, distinct_indices, finite_numbers, positive_ints, probability,
)


@dataclass(frozen=True)
class VisualBackboneConfig:
    image_size: int = 448
    patch_size: int = 14
    in_channels: int = 3
    embed_dim: int = 3200
    depth: int = 45
    num_heads: int = 25
    mlp_ratio: float = 4.0
    qkv_bias: bool = False
    qk_normalization: bool = True
    use_rms_norm: bool = True
    layer_scale_init: float = 0.1
    drop_path_rate: float = 0.0
    attention_dropout: float = 0.0
    projection_dropout: float = 0.0
    norm_eps: float = 1e-6
    chunk_size: int = 32
    freeze: bool = True

    def __post_init__(self):
        positive_ints(image_size=self.image_size, patch_size=self.patch_size, in_channels=self.in_channels,
                      depth=self.depth, chunk_size=self.chunk_size)
        attention_dimensions(self.embed_dim, self.num_heads, self.mlp_ratio, self.attention_dropout)
        probability(self.projection_dropout)
        probability(self.drop_path_rate)
        finite_numbers(0, True, layer_scale_init=self.layer_scale_init)
        finite_numbers(0, False, norm_eps=self.norm_eps)
        booleans(qkv_bias=self.qkv_bias, qk_normalization=self.qk_normalization,
                 use_rms_norm=self.use_rms_norm, freeze=self.freeze)
        if self.image_size % self.patch_size:
            raise ValueError('image_size must be divisible by patch_size')


@dataclass(frozen=True)
class VisualMemoryConfig:
    selected_layers: tuple[int, ...] = (20, 24, 28, 32, 36)
    input_dim: int = 3200
    embed_dim: int = 512
    summary_tokens_per_layer: int = 8
    num_readout_queries: int = 8
    num_heads: int = 8
    readout_layers: int = 2
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    max_grid_size: int = 32
    norm_eps: float = 1e-5
    use_hierarchical_memory: bool = True
    memory_cache_max_subjects: int = 8

    def __post_init__(self):
        distinct_indices(self.selected_layers)
        booleans(use_hierarchical_memory=self.use_hierarchical_memory)
        positive_ints(memory_cache_max_subjects=self.memory_cache_max_subjects)
        finite_numbers(0, False, norm_eps=self.norm_eps)
        if type(self.readout_layers) is not int or self.readout_layers not in (1, 2):
            raise ValueError('readout_layers must be one or two')
        attention_dimensions(self.embed_dim, self.num_heads, self.mlp_ratio, self.dropout)
        positive_ints(input_dim=self.input_dim, summary_tokens_per_layer=self.summary_tokens_per_layer,
                       num_readout_queries=self.num_readout_queries, max_grid_size=self.max_grid_size)
        if not self.selected_layers or self.embed_dim % 4:
            raise ValueError('visual memory needs at least one layer and embed_dim divisible by four')


@dataclass(frozen=True)
class NeuralEncoderConfig:
    modality: str = 'eeg'
    num_channels: int = 63
    num_timepoints: int = 250
    sample_rate_hz: int = 250
    embed_dim: int = 512
    conv_channels: int = 128
    temporal_kernel_sizes: tuple[int, ...] = (9, 17, 25)
    temporal_stride: int = 5
    channel_attention_reduction: int = 4
    num_layers: int = 4
    num_heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    drop_path_rate: float = 0.1
    use_rotary_pos_emb: bool = True
    pool_queries: int = 4
    adapter_num_bases: int = 4
    adapter_rank: int = 8
    adapter_layer_indices: tuple[int, ...] = (0, 1, 2, 3)
    adapter_scale: float = 1.0
    norm_eps: float = 1e-5

    def __post_init__(self):
        attention_dimensions(self.embed_dim, self.num_heads, self.mlp_ratio, self.dropout)
        positive_ints(num_channels=self.num_channels, num_timepoints=self.num_timepoints,
                       conv_channels=self.conv_channels, sample_rate_hz=self.sample_rate_hz,
                       channel_attention_reduction=self.channel_attention_reduction, pool_queries=self.pool_queries,
                       temporal_stride=self.temporal_stride, num_layers=self.num_layers,
                       adapter_num_bases=self.adapter_num_bases, adapter_rank=self.adapter_rank)
        distinct_indices(self.adapter_layer_indices, self.num_layers)
        finite_numbers(0, True, adapter_scale=self.adapter_scale)
        finite_numbers(0, False, norm_eps=self.norm_eps)
        probability(self.drop_path_rate)
        booleans(use_rotary_pos_emb=self.use_rotary_pos_emb)
        if self.use_rotary_pos_emb and (self.embed_dim // self.num_heads) % 2:
            raise ValueError('rotary embedding requires even per-head width')
        if self.modality not in ('eeg', 'meg') or self.num_channels not in (
            (17, 63) if self.modality == 'eeg' else (271,)
        ):
            raise ValueError('supported montages are 17/63-channel EEG and 271-channel MEG')
        kernels = self.temporal_kernel_sizes
        if not isinstance(kernels, tuple) or not kernels or any(type(k) is not int or k < 1 or k % 2 == 0 for k in kernels):
            raise ValueError('temporal_kernel_sizes must be a nonempty tuple of positive odd widths')
        if len(set(kernels)) != len(kernels):
            raise ValueError('temporal receptive fields must be distinct')


@dataclass(frozen=True)
class AdapterInitializerConfig:
    hidden_dim: int = 512
    set_num_heads: int = 8
    set_num_layers: int = 2
    dropout: float = 0.1
    diagnostic_temperature: float = 0.07
    use_induced_set_attention: bool = False
    num_inducing_points: int = 16
    enable_adapter_init: bool = True
    top_k_confusers: int = 5

    def __post_init__(self):
        positive_ints(hidden_dim=self.hidden_dim, set_num_heads=self.set_num_heads,
                       set_num_layers=self.set_num_layers)
        finite_numbers(0, False, diagnostic_temperature=self.diagnostic_temperature)
        positive_ints(num_inducing_points=self.num_inducing_points, top_k_confusers=self.top_k_confusers)
        booleans(use_induced_set_attention=self.use_induced_set_attention, enable_adapter_init=self.enable_adapter_init)
        probability(self.dropout)
        if self.hidden_dim % self.set_num_heads:
            raise ValueError('set_num_heads must divide hidden_dim')


@dataclass(frozen=True)
class ReciprocalCalibrationConfig:
    num_rounds: int = 2
    visual_steps: int = 5
    neural_steps: int = 5
    visual_lr: float = 1e-3
    adapter_lr: float = 1e-2
    norm_lr: float = 1e-4
    pair_temperature: float = 0.07
    relation_temperature: float = 0.15
    lambda_mi: float = 0.1
    lambda_geo: float = 0.001
    lambda_rel: float = 0.5
    lambda_adapter: float = 0.001
    eps: float = 1e-8
    weight_decay: float = 0.0
    enable_visual_calibration: bool = True
    enable_relation_transfer: bool = True
    enable_mi_loss: bool = True
    enable_geo_loss: bool = True
    enable_adapter_reg: bool = True
    enable_neural_calibration: bool = True
    max_grad_norm: float | None = None

    def __post_init__(self):
        if type(self.num_rounds) is not int or self.num_rounds < 0:
            raise ValueError('num_rounds must be a nonnegative integer')
        positive_ints(visual_steps=self.visual_steps, neural_steps=self.neural_steps)
        booleans(enable_neural_calibration=self.enable_neural_calibration)
        if self.max_grad_norm is not None:
            finite_numbers(0, False, max_grad_norm=self.max_grad_norm)
        finite_numbers(0, False, visual_lr=self.visual_lr, adapter_lr=self.adapter_lr, norm_lr=self.norm_lr,
                 pair_temperature=self.pair_temperature, relation_temperature=self.relation_temperature,
                 eps=self.eps)
        finite_numbers(0, True, lambda_mi=self.lambda_mi, lambda_geo=self.lambda_geo,
                 lambda_rel=self.lambda_rel, lambda_adapter=self.lambda_adapter, weight_decay=self.weight_decay)
        booleans(enable_visual_calibration=self.enable_visual_calibration,
                 enable_relation_transfer=self.enable_relation_transfer, enable_mi_loss=self.enable_mi_loss,
                 enable_geo_loss=self.enable_geo_loss, enable_adapter_reg=self.enable_adapter_reg)


@dataclass(frozen=True)
class RetrievalHeadConfig:
    input_dim: int = 512
    hidden_dim: int = 512
    embed_dim: int = 512
    dropout: float = 0.1
    similarity_temperature: float = 0.07
    gallery_chunk_size: int = 256

    def __post_init__(self):
        positive_ints(input_dim=self.input_dim, hidden_dim=self.hidden_dim, embed_dim=self.embed_dim)
        positive_ints(gallery_chunk_size=self.gallery_chunk_size)
        finite_numbers(0, False, similarity_temperature=self.similarity_temperature)
        probability(self.dropout)


@dataclass(frozen=True)
class EpisodicObjectiveConfig:
    lambda_epi: float = 0.3
    base_temperature: float = 0.07
    query_temperature: float = 0.07
    use_first_order: bool = True
    detach_support_memory: bool = True

    def __post_init__(self):
        finite_numbers(0, True, lambda_epi=self.lambda_epi)
        finite_numbers(0, False, base_temperature=self.base_temperature, query_temperature=self.query_temperature)
        booleans(use_first_order=self.use_first_order, detach_support_memory=self.detach_support_memory)


@dataclass(frozen=True)
class AnalysisConfig:
    window_ms: int = 100
    bootstrap_samples: int = 1000
    confidence_level: float = 0.95
    bootstrap_seed: int = 0
    category_names: tuple[str, ...] = ('animal', 'food', 'vehicle', 'tool', 'others')

    def __post_init__(self):
        positive_ints(window_ms=self.window_ms, bootstrap_samples=self.bootstrap_samples)
        finite_numbers(0, False, confidence_level=self.confidence_level)
        if self.confidence_level >= 1:
            raise ValueError('confidence_level must be strictly between zero and one')
        if type(self.bootstrap_seed) is not int or not 0 <= self.bootstrap_seed < 2 ** 64:
            raise ValueError('bootstrap_seed must be an unsigned 64-bit integer')
        if not isinstance(self.category_names, tuple) or not self.category_names:
            raise ValueError('category_names must be a nonempty tuple')
        if any(not isinstance(name, str) or not name.strip() for name in self.category_names):
            raise ValueError('semantic categories require nonempty names')
        if len(set(self.category_names)) != len(self.category_names):
            raise ValueError('semantic category names must be unique')


@dataclass(frozen=True)
class NeuroChordConfig:
    visual: VisualMemoryConfig = field(default_factory=VisualMemoryConfig)
    neural: NeuralEncoderConfig = field(default_factory=NeuralEncoderConfig)
    initializer: AdapterInitializerConfig = field(default_factory=AdapterInitializerConfig)
    calibration: ReciprocalCalibrationConfig = field(default_factory=ReciprocalCalibrationConfig)
    retrieval: RetrievalHeadConfig = field(default_factory=RetrievalHeadConfig)
    backbone: VisualBackboneConfig = field(default_factory=VisualBackboneConfig)
    episodic: EpisodicObjectiveConfig = field(default_factory=EpisodicObjectiveConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)

    def __post_init__(self):
        if not isinstance(self.episodic, EpisodicObjectiveConfig) or not isinstance(self.analysis, AnalysisConfig):
            raise ValueError('invalid episodic or analysis configuration')
        if not isinstance(self.visual, VisualMemoryConfig) or not isinstance(self.neural, NeuralEncoderConfig):
            raise ValueError('invalid visual or neural configuration')
        if not isinstance(self.initializer, AdapterInitializerConfig) or not isinstance(self.calibration, ReciprocalCalibrationConfig):
            raise ValueError('invalid personalization configuration')
        if not isinstance(self.retrieval, RetrievalHeadConfig):
            raise ValueError('invalid retrieval configuration')
        if not isinstance(self.backbone, VisualBackboneConfig) or self.visual.input_dim != self.backbone.embed_dim:
            raise ValueError('visual.input_dim must match backbone.embed_dim')
        distinct_indices(self.visual.selected_layers, self.backbone.depth)
        if not self.visual.embed_dim == self.neural.embed_dim == self.retrieval.input_dim:
            raise ValueError('both encoder widths must match retrieval.input_dim')

    @classmethod
    def for_things_eeg_inter(cls):
        return cls(neural=NeuralEncoderConfig(num_channels=63, num_timepoints=250))

    @classmethod
    def for_things_eeg_intra(cls):
        return cls(neural=NeuralEncoderConfig(num_channels=17, adapter_layer_indices=()))

    @classmethod
    def for_things_meg(cls):
        return cls(neural=NeuralEncoderConfig(modality='meg', num_channels=271, num_timepoints=200,
                                               sample_rate_hz=200, temporal_kernel_sizes=(7, 15, 21), temporal_stride=4))
