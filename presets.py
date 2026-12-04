from __future__ import annotations

from dataclasses import replace

from .config import NeuroChordConfig, VisualBackboneConfig
from .layers.personalization.ablation_profiles import (
    without_adapter_initialization, without_adapter_regularization, without_cross_modal_relational_terms,
    without_geometry_objective, without_hierarchical_memory, without_mi_objective, without_reciprocal_calibration,
    without_relation_objective, without_relation_transfer_step, without_visual_calibration,
)


def things_eeg_inter_subject_config() -> NeuroChordConfig:
    return NeuroChordConfig.for_things_eeg_inter()


def things_eeg_intra_subject_config() -> NeuroChordConfig:
    return NeuroChordConfig.for_things_eeg_intra()


def things_meg_inter_subject_config() -> NeuroChordConfig:
    return NeuroChordConfig.for_things_meg()


def things_meg_intra_subject_config() -> NeuroChordConfig:
    base = things_meg_inter_subject_config()
    return replace(base, neural=replace(base.neural, adapter_layer_indices=()))


def compact_visual_backbone_config() -> VisualBackboneConfig:
    return VisualBackboneConfig(image_size=56, patch_size=14, embed_dim=128, depth=5, num_heads=4, chunk_size=8)


def calibration_ablation_config(component: str, base: NeuroChordConfig | None = None) -> NeuroChordConfig:
    switches = {
        'hierarchical_memory': without_hierarchical_memory,
        'adapter_initialization': without_adapter_initialization,
        'visual_calibration': without_visual_calibration,
        'neural_calibration': without_relation_transfer_step,
        'reciprocal_calibration': without_reciprocal_calibration,
        'mutual_information': without_mi_objective,
        'geometry': without_geometry_objective,
        'relation_transfer': without_relation_objective,
        'adapter_regularization': without_adapter_regularization,
        'cross_modal_relational_terms': without_cross_modal_relational_terms,
    }
    if component not in switches:
        raise ValueError(f'unknown calibration ablation; choose from {tuple(switches)}')
    base = things_eeg_inter_subject_config() if base is None else base
    return switches[component](base)
