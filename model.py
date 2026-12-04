from __future__ import annotations

from collections.abc import Hashable, Iterator, Sequence

import torch
from torch import Tensor, nn

from .backbones.neural.neural_encoder import NeuralEncoder
from .backbones.visual.feature_extractor import MultiLayerVisualExtractor
from .config import NeuroChordConfig
from .heads.retrieval_head import SharedRetrievalHead
from .layers.common.validation import booleans, floating_tensor
from .layers.personalization.adapter_initializer import FewShotAdapterInitializer
from .layers.personalization.episodic_objective import Episode, EpisodicMetaObjective
from .layers.personalization.reciprocal_calibration import ReciprocalCalibrator
from .layers.personalization.state_isolation import SubjectStateManager, target_mode
from .layers.retrieval import (
    NeuralTrialAggregator, SemanticGeometryAnalyzer, SpatioTemporalSensitivityAnalyzer, ZeroShotRetriever,
)
from .layers.visual import (
    HierarchicalVisualMemory, VisualMemoryCache, VisualQueryReadout, VisualSpatialAttribution,
    compose_spatial_attribution,
)
from .structures import (
    AdapterInitializationOutput, CalibrationTrace, EpisodicObjectiveOutput, PersonalizedState,
    PerturbationSensitivityReport, RankedCandidates, RetrievalOutput, SemanticGeometryReport,
    VisualFeatureTap, VisualMemoryBank, VisualReadoutOutput,
)


PatchFeatures = Tensor | Sequence[Tensor] | VisualFeatureTap
SpatialGrids = Sequence[tuple[int, int]]


class NeuroChord(nn.Module):
    def __init__(self, config: NeuroChordConfig | None = None, *, include_visual_backbone: bool = False):
        super().__init__()
        self.config = NeuroChordConfig() if config is None else config
        config = self.config
        booleans(include_visual_backbone=include_visual_backbone)
        if not isinstance(config, NeuroChordConfig):
            raise TypeError('config must be a NeuroChordConfig')
        self.visual_extractor = (MultiLayerVisualExtractor(config.backbone, config.visual.selected_layers)
                                 if include_visual_backbone else None)
        self.visual_memory = HierarchicalVisualMemory(config.visual)
        self.visual_readout = VisualQueryReadout(config.visual)
        self.neural_encoder = NeuralEncoder(config.neural)
        self.retrieval_head = SharedRetrievalHead(config.retrieval)
        self.memory_cache = VisualMemoryCache(config.visual.memory_cache_max_subjects)
        self.register_load_state_dict_post_hook(self._discard_loaded_cache)
        self.retriever = ZeroShotRetriever(config.retrieval, cache=self.memory_cache)
        self.trial_aggregator = NeuralTrialAggregator()
        self.adapter_initializer = FewShotAdapterInitializer(feature_dim=config.retrieval.embed_dim,
                                                            num_bases=config.neural.adapter_num_bases,
                                                            config=config.initializer)
        self.reciprocal_calibrator = ReciprocalCalibrator(config.calibration)
        self.episodic_objective = EpisodicMetaObjective(config.episodic)
        self.semantic_geometry = SemanticGeometryAnalyzer(config.analysis.category_names)
        self.sensitivity_analyzer = SpatioTemporalSensitivityAnalyzer(config.neural.sample_rate_hz, config.analysis)

    @property
    def scorer(self):
        return self.retriever.scorer

    @property
    def logit_scaler(self):
        return self.retriever.logit_scaler

    @property
    def ranker(self):
        return self.retriever.ranker

    @staticmethod
    def _discard_loaded_cache(module, incompatible_keys) -> None:
        module.memory_cache.clear_all()

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        self.memory_cache.clear_all()
        return result

    def train(self, mode: bool = True):
        result = super().train(mode)
        if mode:
            self.memory_cache.clear_subjects()
        return result

    def extract_visual_features(self, images: Tensor) -> VisualFeatureTap:
        if self.visual_extractor is None:
            raise ValueError('construct NeuroChord with include_visual_backbone=True for raw image input')
        return self.visual_extractor(images)

    def encode_image_memory(self, images: Tensor) -> Tensor:
        if self.visual_extractor is None:
            raise ValueError('raw image input requires include_visual_backbone=True')
        chunks = [self.encode_visual_memory(tap) for tap in self.visual_extractor.iter_chunks(images)]
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)

    def build_visual_memory_bank(
        self,
        layer_patch_tokens: PatchFeatures,
        spatial_shapes: SpatialGrids | None = None,
        *,
        active_layer_indices: Sequence[int] | None = None,
        return_weights: bool = False,
    ) -> VisualMemoryBank:
        return self.visual_memory.build_bank(
            layer_patch_tokens,
            spatial_shapes,
            active_layer_indices=active_layer_indices,
            return_weights=return_weights,
        )

    def encode_visual_memory(
        self,
        layer_patch_tokens: PatchFeatures,
        spatial_shapes: SpatialGrids | None = None,
        *,
        active_layer_indices: Sequence[int] | None = None,
    ) -> Tensor:
        return self.visual_memory(
            layer_patch_tokens, spatial_shapes, active_layer_indices=active_layer_indices,
        )

    def _resolve_memory(
        self,
        memory: Tensor | None,
        patches: PatchFeatures | None,
        images: Tensor | None,
        grids: SpatialGrids | None,
        name: str,
    ) -> Tensor:
        if sum(value is not None for value in (memory, patches, images)) != 1:
            raise ValueError(f'provide exactly one of {name}_memory, {name}_patch_tokens and {name}_images')
        if grids is not None and patches is None:
            raise ValueError(f'{name}_spatial_shapes only applies to patch tokens')
        if memory is not None:
            return memory
        if images is not None:
            return self.encode_image_memory(images)
        return self.encode_visual_memory(patches, grids)

    def encode_visual(self, visual_memory: Tensor | VisualMemoryBank, visual_queries: Tensor | None = None) -> Tensor:
        return self.retrieval_head(self.visual_readout(visual_memory, visual_queries))

    def read_visual_with_attribution(
        self,
        visual_memory: Tensor | VisualMemoryBank,
        visual_queries: Tensor | None = None,
        *,
        active_layer_indices: Sequence[int] | None = None,
    ) -> VisualReadoutOutput:
        return self.visual_readout.forward_with_attribution(
            visual_memory, visual_queries, active_layer_indices=active_layer_indices,
        )

    def attribute_visual_patches(
        self,
        bank: VisualMemoryBank,
        visual_queries: Tensor | None = None,
        *,
        spatial_shapes: SpatialGrids | None = None,
        active_layer_indices: Sequence[int] | None = None,
    ) -> tuple[VisualReadoutOutput, VisualSpatialAttribution]:
        result = self.read_visual_with_attribution(
            bank, visual_queries, active_layer_indices=active_layer_indices,
        )
        attribution = compose_spatial_attribution(
            result.query_attention,
            bank,
            active_layer_indices=active_layer_indices,
            spatial_shapes=spatial_shapes,
        )
        return result, attribution

    def encode_neural(self, neural_signal: Tensor, adapter_weights: Tensor | None = None,
                      norm_params: dict[str, tuple[Tensor, Tensor]] | None = None) -> Tensor:
        return self.retrieval_head(self.neural_encoder(neural_signal, adapter_weights, norm_params))

    def initialize_adapter(
        self, support_neural: Tensor, support_memory: Tensor, *, return_report: bool = False,
    ) -> AdapterInitializationOutput:
        if support_neural.ndim != 3 or support_memory.ndim != 3 or not support_neural.size(0) == support_memory.size(0) >= 1:
            raise ValueError('expected at least one paired neural signal and visual memory with equal batch sizes')
        z_e0 = self.encode_neural(support_neural)
        z_i0 = self.encode_visual(support_memory)
        return self.adapter_initializer(z_e0, z_i0, self.visual_readout.shared_queries, return_report=return_report)

    def personalize(
        self,
        support_neural: Tensor,
        support_memory: Tensor | None = None,
        *,
        return_trace: bool = False,
        initialization: AdapterInitializationOutput | None = None,
        support_patch_tokens: PatchFeatures | None = None,
        support_images: Tensor | None = None,
        support_spatial_shapes: SpatialGrids | None = None,
    ) -> PersonalizedState | tuple[PersonalizedState, CalibrationTrace]:
        stochastic_baseline = self.training and initialization is not None
        with target_mode(self), torch.no_grad():
            support_memory = self._resolve_memory(
                support_memory, support_patch_tokens, support_images, support_spatial_shapes, 'support',
            )
            if initialization is None:
                initialization = self.initialize_adapter(support_neural, support_memory)
            baseline = initialization.baseline_visual_embeddings
            calibration = self.config.calibration
            if (stochastic_baseline and calibration.num_rounds and
                    calibration.enable_visual_calibration and calibration.enable_geo_loss):
                baseline = self.encode_visual(support_memory, self.visual_readout.shared_queries)
        return self.reciprocal_calibrator.calibrate(
            support_neural,
            support_memory,
            initialization,
            self.encode_visual,
            self.encode_neural,
            self.neural_encoder,
            baseline,
            return_trace=return_trace,
        )

    def _encode_subject_neural(self, signal: Tensor, state: PersonalizedState | None) -> Tensor:
        if signal.ndim == 4:
            signal = self.trial_aggregator.average_regular_trials(signal)
        if state is None:
            return self.encode_neural(signal)
        SubjectStateManager.validate_compatibility(state, self)
        return self.encode_neural(signal, state.adapter_weights, state.norm_params)

    def _gallery_chunks(self, memory: Tensor, queries: Tensor | None) -> Iterator[Tensor]:
        floating_tensor(memory, 'gallery memory', (None, None, self.config.visual.embed_dim))
        for chunk in memory.split(self.config.retrieval.gallery_chunk_size, dim=0):
            yield self.encode_visual(chunk, queries)

    def _gallery_embeddings(self, memory: Tensor, queries: Tensor | None) -> Tensor:
        chunks = tuple(self._gallery_chunks(memory, queries))
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)

    def retrieve(self, query_neural: Tensor, gallery_memory: Tensor,
                 state: PersonalizedState | None = None) -> RetrievalOutput:
        z_e = self._encode_subject_neural(query_neural, state)
        z_i = self._gallery_embeddings(gallery_memory, None if state is None else state.visual_queries)
        return self.retriever.retrieve(z_e, z_i, state)

    def retrieve_topk(self, query_neural: Tensor, gallery_memory: Tensor, k: int,
                      state: PersonalizedState | None = None) -> RankedCandidates:
        neural = self._encode_subject_neural(query_neural, state)
        visual_queries = None if state is None else state.visual_queries

        chunks = self._gallery_chunks(gallery_memory, visual_queries)
        return self.retriever.retrieve_topk(neural, chunks, k, gallery_size=gallery_memory.size(0))

    def _compress_gallery_patches(
        self,
        patches: PatchFeatures,
        spatial_shapes: SpatialGrids | None,
    ) -> Iterator[Tensor]:
        chunk_size = self.config.retrieval.gallery_chunk_size
        if isinstance(patches, Tensor):
            floating_tensor(patches, 'stacked gallery layers', (None, None, None, self.config.visual.input_dim))
            for chunk in patches.split(chunk_size, dim=0):
                yield self.encode_visual_memory(chunk, spatial_shapes)
            return
        if isinstance(patches, VisualFeatureTap):
            if spatial_shapes is not None:
                raise ValueError('feature taps already contain their spatial grids')
            taps = patches.layer_tokens
            grids = patches.spatial_shapes
        else:
            taps = tuple(patches)
            grids = spatial_shapes
        if not taps:
            raise ValueError('gallery patch features must contain at least one layer')
        batch = None
        for tap in taps:
            floating_tensor(tap, 'gallery layer patches', (batch, None, self.config.visual.input_dim))
            batch = tap.size(0)
        for start in range(0, batch, chunk_size):
            count = min(chunk_size, batch - start)
            block = tuple(tap.narrow(0, start, count) for tap in taps)
            if isinstance(patches, VisualFeatureTap):
                yield self.encode_visual_memory(VisualFeatureTap(block, grids, patches.selected_layers))
            else:
                yield self.encode_visual_memory(block, grids)

    @torch.no_grad()
    def cache_gallery_memory(
        self,
        gallery_memory: Tensor | None = None,
        gallery_patch_tokens: PatchFeatures | None = None,
        gallery_images: Tensor | None = None,
        spatial_shapes: SpatialGrids | None = None,
    ) -> Tensor:
        sources = (gallery_memory, gallery_patch_tokens, gallery_images)
        if sum(source is not None for source in sources) != 1:
            raise ValueError('cache exactly one of gallery memory, patch tokens or images')
        if spatial_shapes is not None and gallery_patch_tokens is None:
            raise ValueError('explicit gallery grids only apply to patch tokens')
        if gallery_memory is not None:
            floating_tensor(gallery_memory, 'gallery memory', (None, None, self.config.visual.embed_dim))
            self.memory_cache.set_gallery_memory(gallery_memory)
        elif gallery_images is not None:
            if self.visual_extractor is None:
                raise ValueError('raw gallery images require include_visual_backbone=True')
            taps = self.visual_extractor.iter_chunks(gallery_images)
            self.memory_cache.set_gallery_chunks(self.encode_visual_memory(tap) for tap in taps)
        else:
            chunks = self._compress_gallery_patches(gallery_patch_tokens, spatial_shapes)
            self.memory_cache.set_gallery_chunks(chunks)
        return self.memory_cache.gallery_memory

    def retrieve_from_cache(
        self, query_neural: Tensor, subject_key: Hashable | None = None, state: PersonalizedState | None = None,
    ) -> RetrievalOutput:
        neural = self._encode_subject_neural(query_neural, state)
        queries = self.visual_readout.shared_queries if state is None else state.visual_queries
        return self.retriever.retrieve_cached(
            neural, self.encode_visual, subject_key=subject_key, state=state, visual_queries=queries,
        )

    def aggregate_trials(self, trials: Tensor, group_ids: Tensor | None = None, num_groups: int | None = None) -> Tensor:
        if group_ids is not None:
            return self.trial_aggregator.average_grouped_trials(trials, group_ids, num_groups)
        if num_groups is not None:
            raise ValueError('num_groups requires explicit trial group IDs')
        if trials.ndim == 3:
            floating_tensor(trials, 'single-trial responses', (None, None, None))
            return trials
        return self.trial_aggregator.average_regular_trials(trials)

    def compute_episodic_objective(
        self, source_neural: Tensor, source_memory: Tensor, episodes: Sequence[Episode],
    ) -> EpisodicObjectiveOutput:
        return self.episodic_objective(self, source_neural, source_memory, episodes)

    @torch.no_grad()
    def analyze_semantic_geometry(
        self, neural_signals: Tensor, category_ids: Tensor, state: PersonalizedState | None = None,
    ) -> SemanticGeometryReport:
        embeddings = self._encode_subject_neural(neural_signals, state)
        return self.semantic_geometry.analyze(embeddings, category_ids)

    @torch.no_grad()
    def analyze_spatiotemporal_sensitivity(
        self, neural_signals: Tensor, target_visual_embeddings: Tensor, state: PersonalizedState | None = None,
        *, include_windows: bool = True, chunk_size: int = 64,
    ) -> PerturbationSensitivityReport:
        if self.training:
            raise ValueError('use eval() before comparing baseline and perturbed neural responses')
        if neural_signals.ndim == 4:
            neural_signals = self.trial_aggregator.average_regular_trials(neural_signals)
        if state is not None:
            SubjectStateManager.validate_compatibility(state, self)
        weights = None if state is None else state.adapter_weights
        norms = None if state is None else state.norm_params

        def encode(signals: Tensor) -> Tensor:
            return self.encode_neural(signals, weights, norms)

        return self.sensitivity_analyzer.analyze(
            encode, neural_signals, target_visual_embeddings, self.neural_encoder.channel_topology,
            include_windows=include_windows, chunk_size=chunk_size,
        )

    def forward(
        self,
        query_neural: Tensor,
        gallery_memory: Tensor | None = None,
        gallery_patch_tokens: PatchFeatures | None = None,
        support_neural: Tensor | None = None,
        support_memory: Tensor | None = None,
        support_patch_tokens: PatchFeatures | None = None,
        state: PersonalizedState | None = None,
        gallery_spatial_shapes: SpatialGrids | None = None,
        support_spatial_shapes: SpatialGrids | None = None,
        *,
        gallery_images: Tensor | None = None,
        support_images: Tensor | None = None,
    ) -> RetrievalOutput:
        gallery_memory = self._resolve_memory(gallery_memory, gallery_patch_tokens, gallery_images,
                                              gallery_spatial_shapes, 'gallery')
        if support_neural is None and any(v is not None for v in (support_memory, support_images, support_patch_tokens,
                                                                   support_spatial_shapes)):
            raise ValueError('support visual inputs require paired support_neural')
        if state is not None and support_neural is not None:
            raise ValueError('provide either a personalized state or calibration pairs')
        if state is None and support_neural is not None:
            if support_neural.ndim != 3:
                raise ValueError('support_neural must have shape [M, C, T]')
            if support_neural.size(0) > 0:
                state = self.personalize(
                    support_neural,
                    support_memory,
                    support_patch_tokens=support_patch_tokens,
                    support_images=support_images,
                    support_spatial_shapes=support_spatial_shapes,
                )
        return self.retrieve(query_neural, gallery_memory, state=state)
