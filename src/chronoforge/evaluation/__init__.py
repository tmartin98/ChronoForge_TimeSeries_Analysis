"""Evaluation framework: metrics, statistical tests, and benchmark reporting."""

from chronoforge.evaluation.metrics import (
    bootstrap_metric,
    crps_ensemble,
    empirical_coverage,
    per_horizon_mae,
    regime_breakdown,
    regime_mask_offpeak,
    regime_mask_peak,
    regime_mask_summer,
    regime_mask_winter,
    wis,
)
from chronoforge.evaluation.diebold_mariano import (
    diebold_mariano,
    dm_matrix,
    friedman_nemenyi,
    plot_dm_heatmap,
    plot_mcb,
)
from chronoforge.evaluation.splitter import (
    mase,
    pinball_loss,
    rmse,
    smape,
    walk_forward_mase,
    walk_forward_splits,
)
from chronoforge.evaluation.latency import benchmark_inference

__all__ = [
    # metrics
    "crps_ensemble",
    "wis",
    "empirical_coverage",
    "bootstrap_metric",
    "per_horizon_mae",
    "regime_breakdown",
    "regime_mask_peak",
    "regime_mask_offpeak",
    "regime_mask_winter",
    "regime_mask_summer",
    # splitter metrics
    "mase",
    "smape",
    "rmse",
    "pinball_loss",
    "walk_forward_splits",
    "walk_forward_mase",
    # latency
    "benchmark_inference",
    # statistical tests + plots
    "diebold_mariano",
    "dm_matrix",
    "friedman_nemenyi",
    "plot_dm_heatmap",
    "plot_mcb",
]

