from dataclasses import replace

from ...config import NeuroChordConfig


def without_hierarchical_memory(config: NeuroChordConfig) -> NeuroChordConfig:
    visual = replace(config.visual, use_hierarchical_memory=False)
    return replace(config, visual=visual)


def without_adapter_initialization(config: NeuroChordConfig) -> NeuroChordConfig:
    initializer = replace(config.initializer, enable_adapter_init=False)
    return replace(config, initializer=initializer)


def without_visual_calibration(config: NeuroChordConfig) -> NeuroChordConfig:
    calibration = replace(config.calibration, enable_visual_calibration=False)
    return replace(config, calibration=calibration)


def without_relation_transfer_step(config: NeuroChordConfig) -> NeuroChordConfig:
    calibration = replace(config.calibration, enable_neural_calibration=False)
    return replace(config, calibration=calibration)


def without_reciprocal_calibration(config: NeuroChordConfig) -> NeuroChordConfig:
    calibration = replace(config.calibration, num_rounds=0)
    return replace(config, calibration=calibration)


def without_mi_objective(config: NeuroChordConfig) -> NeuroChordConfig:
    calibration = replace(config.calibration, enable_mi_loss=False)
    return replace(config, calibration=calibration)


def without_geometry_objective(config: NeuroChordConfig) -> NeuroChordConfig:
    calibration = replace(config.calibration, enable_geo_loss=False)
    return replace(config, calibration=calibration)


def without_relation_objective(config: NeuroChordConfig) -> NeuroChordConfig:
    calibration = replace(config.calibration, enable_relation_transfer=False)
    return replace(config, calibration=calibration)


def without_adapter_regularization(config: NeuroChordConfig) -> NeuroChordConfig:
    calibration = replace(config.calibration, enable_adapter_reg=False)
    return replace(config, calibration=calibration)


def without_cross_modal_relational_terms(config: NeuroChordConfig) -> NeuroChordConfig:
    calibration = replace(config.calibration, enable_mi_loss=False, enable_relation_transfer=False)
    return replace(config, calibration=calibration)
