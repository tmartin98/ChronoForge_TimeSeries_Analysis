"""Inference latency benchmarking utility.

Measures wall-clock predict() latency for any BaseForecaster after fit().
Results (p50/p95/p99 in ms) can be logged to MLflow.

Usage
-----
    from chronoforge.evaluation.latency import benchmark_inference
    stats = benchmark_inference(model, horizon=24, n_runs=100)
    # {"p50": 12.3, "p95": 18.7, "p99": 23.1, "min": 10.0, "max": 25.4}
"""

from __future__ import annotations

import logging
import time

import numpy as np

from chronoforge.models.base import BaseForecaster

log = logging.getLogger(__name__)


def benchmark_inference(
    model: BaseForecaster,
    horizon: int = 24,
    n_runs: int = 100,
    n_warmup: int = 5,
) -> dict[str, float]:
    """Measure predict() latency percentiles in milliseconds.

    Parameters
    ----------
    model:
        A fitted ``BaseForecaster`` instance (``fit()`` must already be called).
    horizon:
        Forecast horizon passed to ``predict()``.
    n_runs:
        Number of timed repetitions.
    n_warmup:
        Number of un-timed warm-up calls (to prime GPU kernels / JIT caches).

    Returns
    -------
    dict with keys ``p50``, ``p95``, ``p99``, ``min``, ``max`` (all in ms).
    """
    log.info("Warming up %s (%d calls)…", model.name, n_warmup)
    for _ in range(n_warmup):
        model.predict(horizon)

    log.info("Benchmarking %s (%d runs)…", model.name, n_runs)
    times_ms: list[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        model.predict(horizon)
        times_ms.append((time.perf_counter() - t0) * 1_000)

    arr = np.array(times_ms)
    stats = {
        "p50":  float(np.percentile(arr, 50)),
        "p95":  float(np.percentile(arr, 95)),
        "p99":  float(np.percentile(arr, 99)),
        "min":  float(arr.min()),
        "max":  float(arr.max()),
    }
    log.info(
        "%s latency — p50=%.1fms  p95=%.1fms  p99=%.1fms",
        model.name, stats["p50"], stats["p95"], stats["p99"],
    )
    return stats
