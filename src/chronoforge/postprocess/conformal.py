"""Split conformal prediction and EnbPI wrappers.

Provides calibrated prediction intervals with distribution-free, finite-sample
coverage guarantees via split conformal prediction, and EnbPI for
time-series blocks using MAPIE.

References
----------
* Angelopoulos & Bates (2022). "A Gentle Introduction to Conformal Prediction".
* Xu & Xie (2021). "Conformal Prediction Interval for Dynamic Time-Series". (EnbPI)
* Gibbs & Candès (2021). "Adaptive Conformal Inference Under Distribution Shift". (ACI)
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from chronoforge.models.base import BaseForecaster, ForecastResult

if TYPE_CHECKING:
    pass  # kept for future type-only imports

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Split Conformal Wrapper
# ---------------------------------------------------------------------------


class SplitConformalWrapper(BaseForecaster):
    """Wrap any ``BaseForecaster`` with split conformal prediction intervals.

    The wrapper delegates all ``fit`` / ``predict`` calls to the underlying
    model and adds symmetric intervals  ``[y_hat − q̂, y_hat + q̂]``  derived
    from calibration-set nonconformity scores.

    Guarantees
    ----------
    For i.i.d. (or exchangeable) calibration data and any miscoverage
    level *α*:

        P(y ∈ [ŷ − q̂, ŷ + q̂]) ≥ 1 − α

    Parameters
    ----------
    base_forecaster:
        Any ``BaseForecaster`` (fitted or unfitted).
    alpha:
        Miscoverage level; default 0.1 → 90 % nominal coverage.
    """

    def __init__(
        self,
        base_forecaster: BaseForecaster,
        alpha: float = 0.1,
    ) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
        self._model = base_forecaster
        self.alpha = alpha
        self._q_hat: float | None = None

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    def calibrate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> None:
        """Compute the conformal quantile from calibration-set residuals.

        Uses the finite-sample-valid level  ⌈(n+1)(1−α)⌉/n  from
        Angelopoulos & Bates (2022), clipped to 1.0 for tiny sets.

        Parameters
        ----------
        y_true:
            Ground-truth values on the calibration hold-out.
        y_pred:
            Point-forecast predictions on the calibration hold-out.
        """
        if len(y_true) != len(y_pred):
            raise ValueError(
                f"y_true and y_pred must have the same length, "
                f"got {len(y_true)} vs {len(y_pred)}."
            )
        residuals = np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))
        n = len(residuals)
        # Finite-sample-corrected quantile level (never exceeds 1)
        level = min(np.ceil((n + 1) * (1.0 - self.alpha)) / n, 1.0)
        self._q_hat = float(np.quantile(residuals, level))
        log.info(
            "Conformal calibration: n_cal=%d, alpha=%.2f, q_hat=%.4f",
            n,
            self.alpha,
            self._q_hat,
        )

    # ------------------------------------------------------------------
    # BaseForecaster interface
    # ------------------------------------------------------------------

    def fit(self, train: pl.DataFrame, **kwargs: object) -> None:
        """Delegate to the underlying forecaster."""
        self._model.fit(train, **kwargs)

    def predict(
        self,
        horizon: int,
        exog_future: pl.DataFrame | None = None,
    ) -> ForecastResult:
        """Generate point forecasts with conformal intervals.

        Returns
        -------
        ForecastResult
            ``quantiles`` DataFrame has columns ``timestamp``, ``y_lo``,
            ``y_hi``.  ``metadata`` carries ``q_hat`` and ``alpha``.

        Raises
        ------
        RuntimeError
            If ``calibrate()`` has not been called yet.
        """
        if self._q_hat is None:
            raise RuntimeError(
                "Call calibrate() (or SplitConformalWrapper.from_calibration()) "
                "before predict()."
            )
        result = self._model.predict(horizon, exog_future)
        y_hat = result.point["y_hat"].to_numpy()
        y_lo = y_hat - self._q_hat
        y_hi = y_hat + self._q_hat

        intervals = result.point.select("timestamp").with_columns(
            [
                pl.Series("y_lo", y_lo),
                pl.Series("y_hi", y_hi),
            ]
        )
        return ForecastResult(
            point=result.point,
            quantiles=intervals,
            model_name=f"Conformal({result.model_name}, α={self.alpha})",
            elapsed_sec=result.elapsed_sec,
            metadata={
                **result.metadata,
                "q_hat": self._q_hat,
                "alpha": self.alpha,
                "conformal_method": "split",
            },
        )

    @property
    def supports_exogenous(self) -> bool:
        return self._model.supports_exogenous

    @property
    def supports_quantiles(self) -> bool:
        return True  # conformal always adds intervals

    # ------------------------------------------------------------------
    # Classmethod constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_calibration(
        cls,
        base_forecaster: BaseForecaster,
        y_cal_true: np.ndarray,
        y_cal_pred: np.ndarray,
        alpha: float = 0.1,
    ) -> SplitConformalWrapper:
        """Construct and immediately calibrate a conformal wrapper.

        Parameters
        ----------
        base_forecaster:
            A fitted ``BaseForecaster``.
        y_cal_true:
            Ground-truth values on the calibration hold-out.
        y_cal_pred:
            Point forecasts on the calibration hold-out.
        alpha:
            Miscoverage level (default 0.1 → 90 % intervals).
        """
        wrapper = cls(base_forecaster, alpha=alpha)
        wrapper.calibrate(y_cal_true, y_cal_pred)
        return wrapper


# ---------------------------------------------------------------------------
# EnbPI Wrapper (MAPIE-based, sklearn-compatible estimator)
# ---------------------------------------------------------------------------


class EnbPIWrapper:
    """EnbPI conformal intervals via MAPIE ``MapieTimeSeriesRegressor``.

    Wraps any scikit-learn compatible estimator (e.g. ``LGBMRegressor``)
    with block-bootstrap conformal prediction for time series.

    Unlike ``SplitConformalWrapper``, this class works directly with
    feature matrices ``X`` / ``y`` rather than our ``BaseForecaster``
    protocol — it is intended for the LightGBM use-case where lag
    features are available as a ``numpy`` array.

    Parameters
    ----------
    estimator:
        Any sklearn-compatible regressor.
    n_resamplings:
        Number of block-bootstrap resamplings (10 → fast, 30 → more precise).
    block_length:
        Length of each bootstrap block.  24 = 1 day of hourly data.
    alpha:
        Miscoverage level (default 0.1 → 90 % intervals).
    random_state:
        Reproducibility seed.
    """

    def __init__(
        self,
        estimator: object,
        n_resamplings: int = 10,
        block_length: int = 24,
        alpha: float = 0.1,
        random_state: int = 42,
    ) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
        self._estimator = estimator
        self.n_resamplings = n_resamplings
        self.block_length = block_length
        self.alpha = alpha
        self.random_state = random_state
        self._mapie: object = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> EnbPIWrapper:
        """Fit MAPIE EnbPI on feature matrix X and targets y.

        Parameters
        ----------
        X:
            Feature matrix (n_samples, n_features).
        y:
            Target array (n_samples,).
        """
        from mapie.regression import MapieTimeSeriesRegressor  # noqa: PLC0415
        from mapie.subsample import BlockBootstrap  # noqa: PLC0415

        cv = BlockBootstrap(
            n_resamplings=self.n_resamplings,
            length=self.block_length,
            overlapping=False,
            random_state=self.random_state,
        )
        self._mapie = MapieTimeSeriesRegressor(
            estimator=self._estimator,
            method="enbpi",
            cv=cv,
            agg_function="mean",
        )
        t0 = time.perf_counter()
        self._mapie.fit(X, y)  # type: ignore[union-attr]
        log.info(
            "EnbPI fit: %.2f s | n_resamplings=%d, block_length=%d",
            time.perf_counter() - t0,
            self.n_resamplings,
            self.block_length,
        )
        return self

    def predict(
        self,
        X: np.ndarray,
        timestamps: list | None = None,
    ) -> pl.DataFrame:
        """Predict point forecasts and EnbPI intervals.

        Parameters
        ----------
        X:
            Feature matrix for the test/forecast window.
        timestamps:
            Optional list of timestamp values for the output DataFrame.

        Returns
        -------
        pl.DataFrame
            Columns: ``y_hat``, ``y_lo``, ``y_hi`` (+ ``timestamp`` if
            *timestamps* is provided).
        """
        if self._mapie is None:
            raise RuntimeError("Call fit() before predict().")

        y_pred, y_pis = self._mapie.predict(X, alpha=[self.alpha])  # type: ignore[union-attr]
        # y_pis shape: (n_samples, 2, n_alpha)
        y_lo = y_pis[:, 0, 0]
        y_hi = y_pis[:, 1, 0]

        data: dict[str, list | np.ndarray] = {
            "y_hat": y_pred,
            "y_lo": y_lo,
            "y_hi": y_hi,
        }
        if timestamps is not None:
            data = {"timestamp": timestamps, **data}
        return pl.DataFrame(data)


# ---------------------------------------------------------------------------
# Adaptive Conformal Inference (ACI) — fallback for non-stationary series
# ---------------------------------------------------------------------------


def adaptive_conformal_update(
    alpha_t: float,
    y_true: float,
    y_lo: float,
    y_hi: float,
    alpha_target: float,
    gamma: float = 0.005,
) -> float:
    """Single-step ACI update (Gibbs & Candès, 2021).

    Adjusts the running miscoverage level based on whether the latest
    observation fell inside the prediction interval.

    Parameters
    ----------
    alpha_t:
        Current (adaptive) miscoverage level.
    y_true:
        Latest observed value.
    y_lo, y_hi:
        Lower and upper bounds of the current interval.
    alpha_target:
        Nominal target miscoverage level (e.g. 0.1).
    gamma:
        Step-size for the gradient update (default 0.005).

    Returns
    -------
    float
        Updated alpha for the next step.
    """
    error = 0 if y_lo <= y_true <= y_hi else 1
    return float(alpha_t + gamma * (alpha_target - error))


# ---------------------------------------------------------------------------
# Diagnostic functions
# ---------------------------------------------------------------------------


def rolling_coverage(
    y_true: pl.Series | np.ndarray,
    y_lo: pl.Series | np.ndarray,
    y_hi: pl.Series | np.ndarray,
    window: int = 168,
) -> pl.Series:
    """Compute rolling empirical coverage (fraction of y inside the interval).

    Parameters
    ----------
    y_true, y_lo, y_hi:
        Arrays of equal length.
    window:
        Rolling window size.  Default 168 = 1 week of hourly data.

    Returns
    -------
    pl.Series
        Rolling coverage in [0, 1]; first ``window − 1`` values are null
        (Polars rolling_mean behaviour with ``min_periods=window``).
    """
    _to_series = lambda a: pl.Series(a) if isinstance(a, np.ndarray) else a  # noqa: E731
    y_true_s = _to_series(y_true)
    y_lo_s = _to_series(y_lo)
    y_hi_s = _to_series(y_hi)

    inside = ((y_true_s >= y_lo_s) & (y_true_s <= y_hi_s)).cast(pl.Float64)
    return inside.rolling_mean(window_size=window)


def coverage_fraction(
    y_true: np.ndarray,
    y_lo: np.ndarray,
    y_hi: np.ndarray,
) -> float:
    """Overall empirical coverage fraction (scalar)."""
    return float(np.mean((y_true >= y_lo) & (y_true <= y_hi)))


def winkler_score(
    y_true: np.ndarray,
    y_lo: np.ndarray,
    y_hi: np.ndarray,
    alpha: float,
) -> float:
    """Winkler interval score — lower is better.

    Penalises both wide intervals and mis-coverage symmetrically:

    .. math::

        S = (U - L)
          + \\frac{2}{\\alpha} \\max(0, L - y)
          + \\frac{2}{\\alpha} \\max(0, y - U)

    Parameters
    ----------
    y_true:
        Observed values.
    y_lo, y_hi:
        Lower (L) and upper (U) interval bounds.
    alpha:
        Miscoverage level used to build the interval.
    """
    width = y_hi - y_lo
    penalty_lo = np.maximum(0.0, y_lo - y_true)
    penalty_hi = np.maximum(0.0, y_true - y_hi)
    scores = width + (2.0 / alpha) * (penalty_lo + penalty_hi)
    return float(np.mean(scores))


def coverage_report(
    y_true: np.ndarray,
    y_lo: np.ndarray,
    y_hi: np.ndarray,
    alpha: float = 0.1,
    label: str = "model",
) -> dict[str, object]:
    """Compute all conformal quality metrics in one call.

    Returns
    -------
    dict
        Keys: ``label``, ``coverage``, ``mean_width``, ``winkler``.
    """
    return {
        "label": label,
        "coverage": coverage_fraction(y_true, y_lo, y_hi),
        "mean_width": float(np.mean(y_hi - y_lo)),
        "winkler": winkler_score(y_true, y_lo, y_hi, alpha=alpha),
    }
