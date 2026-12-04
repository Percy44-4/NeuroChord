from .common import FeedForward as _FeedForward, MultiHeadAttention, functional_layer_norm
from .personalization import (
    BidirectionalInfoNCE, EpisodicMetaObjective, FewShotAdapterInitializer, FirstOrderMetaBridge,
    InducedSetAttentionBlock, PairDiagnosticsBuilder, PermutationInvariantSetEncoder, PoolingByMultiheadAttention,
    ReciprocalCalibrator, ReciprocalObjectiveSuite, SetAttentionBlock, SubjectStateManager,
    build_personalized_state, detach_norm_params, empirical_joint_mutual_information, freeze_source_modules,
    relationship_distribution, resolve_source_roots, rowwise_jensen_shannon_divergence,
    state_delta_summary, symmetric_retrieval_cross_entropy, target_mode, visual_geometry_anchor_loss,
    without_adapter_initialization, without_adapter_regularization, without_cross_modal_relational_terms,
    without_geometry_objective, without_hierarchical_memory, without_mi_objective, without_reciprocal_calibration,
    without_relation_objective, without_relation_transfer_step, without_visual_calibration,
)
from .visual import (
    HierarchicalVisualMemory, IntraLayerCompressor, SingleVectorLayerPooler, SpatialLayerPositionEncoder,
    VisualMemoryCache, VisualQueryReadout, VisualSpatialAttribution, build_2d_sincos_grid,
    compose_spatial_attribution, compression_entropy,
)
from .retrieval import NeuralTrialAggregator, SemanticGeometryAnalyzer, SpatioTemporalSensitivityAnalyzer, ZeroShotRetriever


class FeedForward(_FeedForward):
    def __init__(self, embed_dim: int, mlp_ratio: float, dropout: float):
        super().__init__(embed_dim, int(embed_dim * mlp_ratio), dropout)


def apply_layer_norm(x, norm_layer, norm_params=None, key=None):
    affines = norm_params if norm_params is not None and key in norm_params else None
    return functional_layer_norm(x, norm_layer, affines, key)


__all__ = (
    'FeedForward', 'MultiHeadAttention', 'apply_layer_norm',
    'BidirectionalInfoNCE', 'EpisodicMetaObjective', 'FewShotAdapterInitializer', 'FirstOrderMetaBridge',
    'InducedSetAttentionBlock', 'PairDiagnosticsBuilder', 'PermutationInvariantSetEncoder',
    'PoolingByMultiheadAttention', 'ReciprocalCalibrator', 'ReciprocalObjectiveSuite', 'SetAttentionBlock',
    'SubjectStateManager', 'build_personalized_state', 'detach_norm_params', 'empirical_joint_mutual_information',
    'freeze_source_modules', 'relationship_distribution', 'resolve_source_roots', 'rowwise_jensen_shannon_divergence',
    'symmetric_retrieval_cross_entropy', 'target_mode', 'visual_geometry_anchor_loss', 'HierarchicalVisualMemory',
    'IntraLayerCompressor', 'SingleVectorLayerPooler', 'SpatialLayerPositionEncoder', 'VisualMemoryCache',
    'VisualQueryReadout', 'build_2d_sincos_grid', 'NeuralTrialAggregator', 'SemanticGeometryAnalyzer',
    'SpatioTemporalSensitivityAnalyzer', 'ZeroShotRetriever',
    'VisualSpatialAttribution', 'compose_spatial_attribution', 'compression_entropy', 'state_delta_summary',
    'without_adapter_initialization', 'without_adapter_regularization', 'without_cross_modal_relational_terms',
    'without_geometry_objective', 'without_hierarchical_memory', 'without_mi_objective', 'without_reciprocal_calibration',
    'without_relation_objective', 'without_relation_transfer_step', 'without_visual_calibration',
)
