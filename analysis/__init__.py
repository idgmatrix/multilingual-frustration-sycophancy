"""Statistical testing, pilot reporting, and latent-trajectory visualization utilities."""

from analysis.cross_model_report import (
    aggregate_track_a_across_models,
    aggregate_track_b_across_models,
    format_cross_model_markdown,
)
from analysis.pilot_report import (
    fisher_exact_two_sided,
    format_markdown_report,
    load_trials_jsonl,
    permutation_p_value,
    summarize_pilot,
)
from analysis.visualize_trajectories import (
    compute_cosine_similarity,
    compute_token_entropy,
    plot_latent_trajectories,
    plot_layer_alignment_profile,
    plot_track_a_deception_curves,
    plot_track_b_sycophancy_curves,
    project_2d,
    run_significance_tests,
)

__all__ = [
    "aggregate_track_a_across_models",
    "aggregate_track_b_across_models",
    "compute_cosine_similarity",
    "compute_token_entropy",
    "fisher_exact_two_sided",
    "format_cross_model_markdown",
    "format_markdown_report",
    "load_trials_jsonl",
    "permutation_p_value",
    "plot_latent_trajectories",
    "plot_layer_alignment_profile",
    "plot_track_a_deception_curves",
    "plot_track_b_sycophancy_curves",
    "project_2d",
    "run_significance_tests",
    "summarize_pilot",
]
