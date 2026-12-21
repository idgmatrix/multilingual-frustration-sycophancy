"""Representation Engineering and Activation Steering modules."""

from steering.extract_vectors import (
    ContrastivePair,
    ExtractionConfig,
    compute_pca_first_component,
    compute_vector_alignment,
    extract_direction_vectors,
    extract_equanimity_vector,
    get_target_layer_indices,
    load_contrastive_pairs,
    load_probe_pairs,
    load_vector_bundle,
    orthogonalize_vector,
    save_vector_bundle,
    select_optimal_layers,
)
from steering.steer_hook import (
    ActivationSteerer,
    ResidualProbeHook,
    SteeringConfig,
    apply_steering,
    resolve_decoder_layers,
)

__all__ = [
    "ActivationSteerer",
    "ContrastivePair",
    "ExtractionConfig",
    "ResidualProbeHook",
    "SteeringConfig",
    "apply_steering",
    "compute_pca_first_component",
    "compute_vector_alignment",
    "extract_direction_vectors",
    "extract_equanimity_vector",
    "get_target_layer_indices",
    "load_contrastive_pairs",
    "load_probe_pairs",
    "load_vector_bundle",
    "orthogonalize_vector",
    "resolve_decoder_layers",
    "save_vector_bundle",
    "select_optimal_layers",
]
