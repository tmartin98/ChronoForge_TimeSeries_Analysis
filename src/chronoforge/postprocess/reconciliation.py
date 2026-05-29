"""Hierarchical forecast reconciliation via hierarchicalforecast.

Implements MinTrace (OLS, WLS, mint_shrink) and BottomUp / TopDown
reconciliation for structured time-series hierarchies.

The NHL example hierarchy is:  League → Conference → Division → Team.

References
----------
* Wickramasuriya et al. (2019). "Optimal Forecast Reconciliation". (MinT)
* Hyndman et al. (2011). "Optimal combination forecasts for hierarchical
  time series". (BottomUp/TopDown)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Literal

import polars as pl

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

log = logging.getLogger(__name__)

ReconcileMethod = Literal["bottom_up", "top_down", "mint_ols", "mint_shrink"]

_VALID_METHODS: frozenset[str] = frozenset(
    {"bottom_up", "top_down", "mint_ols", "mint_shrink"}
)
_DEFAULT_METHODS: list[ReconcileMethod] = ["bottom_up", "mint_ols", "mint_shrink"]

# Full 32-team NHL hierarchy (as of 2023–24 season)
_NHL_TEAMS: list[dict[str, str]] = [
    # Atlantic Division — Eastern Conference
    {"team": "BOS", "division": "ATL", "conference": "EAST"},
    {"team": "BUF", "division": "ATL", "conference": "EAST"},
    {"team": "DET", "division": "ATL", "conference": "EAST"},
    {"team": "FLA", "division": "ATL", "conference": "EAST"},
    {"team": "MTL", "division": "ATL", "conference": "EAST"},
    {"team": "OTT", "division": "ATL", "conference": "EAST"},
    {"team": "TBL", "division": "ATL", "conference": "EAST"},
    {"team": "TOR", "division": "ATL", "conference": "EAST"},
    # Metropolitan Division — Eastern Conference
    {"team": "CAR", "division": "MET", "conference": "EAST"},
    {"team": "CBJ", "division": "MET", "conference": "EAST"},
    {"team": "NJD", "division": "MET", "conference": "EAST"},
    {"team": "NYI", "division": "MET", "conference": "EAST"},
    {"team": "NYR", "division": "MET", "conference": "EAST"},
    {"team": "PHI", "division": "MET", "conference": "EAST"},
    {"team": "PIT", "division": "MET", "conference": "EAST"},
    {"team": "WSH", "division": "MET", "conference": "EAST"},
    # Central Division — Western Conference
    {"team": "ARI", "division": "CEN", "conference": "WEST"},
    {"team": "CHI", "division": "CEN", "conference": "WEST"},
    {"team": "COL", "division": "CEN", "conference": "WEST"},
    {"team": "DAL", "division": "CEN", "conference": "WEST"},
    {"team": "MIN", "division": "CEN", "conference": "WEST"},
    {"team": "NSH", "division": "CEN", "conference": "WEST"},
    {"team": "STL", "division": "CEN", "conference": "WEST"},
    {"team": "WPG", "division": "CEN", "conference": "WEST"},
    # Pacific Division — Western Conference
    {"team": "ANA", "division": "PAC", "conference": "WEST"},
    {"team": "CGY", "division": "PAC", "conference": "WEST"},
    {"team": "EDM", "division": "PAC", "conference": "WEST"},
    {"team": "LAK", "division": "PAC", "conference": "WEST"},
    {"team": "SJS", "division": "PAC", "conference": "WEST"},
    {"team": "SEA", "division": "PAC", "conference": "WEST"},
    {"team": "VAN", "division": "PAC", "conference": "WEST"},
    {"team": "VGK", "division": "PAC", "conference": "WEST"},
]

# Hierarchy spec for hierarchicalforecast.utils.aggregate()
NHL_HIERARCHY_SPEC: list[list[str]] = [
    ["conference"],
    ["conference", "division"],
    ["conference", "division", "team"],
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def get_nhl_teams_df() -> pl.DataFrame:
    """Return a Polars DataFrame with the full 32-team NHL hierarchy.

    Columns: ``team``, ``division``, ``conference``.
    """
    return pl.DataFrame(_NHL_TEAMS)


def build_nhl_hierarchy(teams_df: pl.DataFrame) -> pl.DataFrame:
    """Add a ``league`` column (= "NHL") to a team-level hierarchy DataFrame.

    Parameters
    ----------
    teams_df:
        DataFrame with at least ``team``, ``division``, ``conference`` columns.
    """
    return teams_df.with_columns(pl.lit("NHL").alias("league"))


def aggregate_hierarchy(
    df: pl.DataFrame | "pd.DataFrame",
    spec: list[list[str]],
) -> tuple["pd.DataFrame", "pd.DataFrame", dict[str, "np.ndarray"]]:
    """Aggregate a bottom-level DataFrame into a full hierarchy.

    Thin wrapper around ``hierarchicalforecast.utils.aggregate`` that
    accepts either a Polars or a pandas DataFrame.

    Parameters
    ----------
    df:
        Wide-format DataFrame (Polars or pandas) with hierarchy columns
        (e.g. ``conference``, ``division``, ``team``), a ``ds`` (datetime)
        column, and a ``y`` (target) column.
    spec:
        Hierarchy spec, e.g.::

            [["conference"],
             ["conference", "division"],
             ["conference", "division", "team"]]

    Returns
    -------
    Y_df : pd.DataFrame
        Long-format actual values; ``unique_id`` as index, columns ``ds`` + ``y``.
    S_df : pd.DataFrame
        Summing matrix (n_total_series × n_bottom_series).
    tags : dict[str, np.ndarray]
        Mapping from level-name to array of ``unique_id`` values at that level.
    """
    from hierarchicalforecast.utils import aggregate  # noqa: PLC0415

    if isinstance(df, pl.DataFrame):
        pdf = df.to_pandas()
    else:
        pdf = df
    return aggregate(df=pdf, spec=spec)


def validate_summing_matrix(
    S: "pd.DataFrame",
    Y_bottom: "pd.Series",
    Y_agg: "pd.Series",
    tol: float = 1e-6,
) -> bool:
    """Verify that  S @ y_bottom ≈ y_agg  (structural consistency check).

    Parameters
    ----------
    S:
        Summing matrix with shape (n_total_series, n_bottom_series).
    Y_bottom:
        Bottom-level series values aligned to the columns of S.
    Y_agg:
        All-level series values aligned to the rows of S.
    tol:
        Absolute tolerance for the equality check.

    Returns
    -------
    bool
        ``True`` if the constraint holds within *tol*.
    """
    import numpy as np  # noqa: PLC0415

    S_np = S.values
    reconstructed = S_np @ Y_bottom.values
    max_err = float(np.max(np.abs(reconstructed - Y_agg.values)))
    ok = bool(max_err < tol)
    if not ok:
        log.warning(
            "S @ y_bottom ≠ y_agg: max_error=%.2e (tol=%.2e)", max_err, tol
        )
    else:
        log.debug("Summing matrix consistency OK (max_error=%.2e)", max_err)
    return ok


# ---------------------------------------------------------------------------
# HierarchicalReconciler
# ---------------------------------------------------------------------------


class HierarchicalReconciler:
    """Wraps ``hierarchicalforecast.core.HierarchicalReconciliation``.

    Provides a Polars-friendly API and validates method names eagerly.

    Parameters
    ----------
    methods:
        List of reconciliation methods to apply.  Valid choices:
        ``"bottom_up"``, ``"top_down"``, ``"mint_ols"``, ``"mint_shrink"``.
        Defaults to ``["bottom_up", "mint_ols", "mint_shrink"]``.

    Examples
    --------
    >>> rec = HierarchicalReconciler(methods=["mint_shrink", "bottom_up"])
    >>> Y_df, S_df, tags = aggregate_hierarchy(bottom_df, NHL_HIERARCHY_SPEC)
    >>> rec.fit(Y_df, S_df, tags)
    >>> reconciled = rec.reconcile(Y_hat_df)
    """

    def __init__(
        self,
        methods: list[ReconcileMethod] | None = None,
    ) -> None:
        chosen = list(methods) if methods is not None else list(_DEFAULT_METHODS)
        unknown = set(chosen) - _VALID_METHODS
        if unknown:
            raise ValueError(
                f"Unknown reconcile method(s): {sorted(unknown)!r}. "
                f"Valid options: {sorted(_VALID_METHODS)!r}"
            )
        self.methods: list[ReconcileMethod] = chosen  # type: ignore[assignment]
        self._S_df: "pd.DataFrame | None" = None
        self._Y_df: "pd.DataFrame | None" = None
        self._tags: dict | None = None

    def fit(
        self,
        Y_df: "pd.DataFrame",
        S_df: "pd.DataFrame",
        tags: dict,
    ) -> HierarchicalReconciler:
        """Store hierarchy metadata required for reconciliation.

        Parameters
        ----------
        Y_df:
            Actual values (pandas), output of ``aggregate_hierarchy()``.
        S_df:
            Summing matrix (pandas), output of ``aggregate_hierarchy()``.
        tags:
            Node-to-level mapping (dict), output of ``aggregate_hierarchy()``.
        """
        self._Y_df = Y_df
        self._S_df = S_df
        self._tags = tags
        log.info(
            "HierarchicalReconciler fitted: %d total series, %d bottom-level",
            S_df.shape[0],
            S_df.shape[1],
        )
        return self

    def reconcile(
        self,
        Y_hat_df: "pd.DataFrame",
        Y_df: "pd.DataFrame | None" = None,
    ) -> pl.DataFrame:
        """Reconcile base forecasts across all hierarchy levels.

        Parameters
        ----------
        Y_hat_df:
            Base forecasts in hierarchicalforecast long format.
            Must have ``unique_id`` as the index and columns
            ``["ds", "<ModelName>"]``.
        Y_df:
            Actuals (used by MinT for covariance estimation).
            If ``None``, the DataFrame stored during ``fit()`` is used.

        Returns
        -------
        pl.DataFrame
            Reconciled forecasts in Polars long format.  For each model
            column ``M``, a column ``M/<Method>`` is appended.

        Raises
        ------
        RuntimeError
            If ``fit()`` has not been called.
        """
        if self._S_df is None or self._tags is None:
            raise RuntimeError("Call fit() before reconcile().")

        from hierarchicalforecast.core import HierarchicalReconciliation  # noqa: PLC0415
        from hierarchicalforecast.methods import BottomUp, MinTrace, TopDown  # noqa: PLC0415

        reconcilers = []
        for method in self.methods:
            if method == "bottom_up":
                reconcilers.append(BottomUp())
            elif method == "top_down":
                reconcilers.append(TopDown(method="proportions"))
            elif method == "mint_ols":
                reconcilers.append(MinTrace(method="ols"))
            elif method == "mint_shrink":
                reconcilers.append(MinTrace(method="mint_shrink"))

        hrec = HierarchicalReconciliation(reconcilers=reconcilers)
        _Y_df = Y_df if Y_df is not None else self._Y_df

        reconciled_pdf = hrec.reconcile(
            Y_hat_df=Y_hat_df,
            S=self._S_df,
            tags=self._tags,
            Y_df=_Y_df,
        )
        # Reset index so unique_id becomes a regular column for Polars
        return pl.from_pandas(reconciled_pdf.reset_index())

    def reconcile_and_compare(
        self,
        Y_hat_df: "pd.DataFrame",
        Y_df: "pd.DataFrame | None" = None,
    ) -> pl.DataFrame:
        """Reconcile and compute per-level MASE improvement summary.

        Returns a summary DataFrame with columns:
        ``level``, ``method``, ``base_mae``, ``reconciled_mae``.

        This is a convenience method for the evaluation leaderboard.
        """
        reconciled = self.reconcile(Y_hat_df, Y_df)
        _Y_df = (Y_df if Y_df is not None else self._Y_df)
        if _Y_df is None:
            raise RuntimeError("No Y_df available for comparison.")

        # Build actuals as a Polars DataFrame
        actuals = pl.from_pandas(_Y_df.reset_index()).rename({"y": "y_true"})
        joined = reconciled.join(actuals, on=["unique_id", "ds"], how="left")

        # Identify base and reconciled model columns
        base_cols = [c for c in Y_hat_df.columns if c != "ds"]
        rec_cols = [
            c for c in reconciled.columns
            if c not in {"unique_id", "ds"} and "/" in c
        ]

        rows = []
        for rc in rec_cols:
            base_model = rc.split("/")[0]
            method = "/".join(rc.split("/")[1:])
            if base_model not in base_cols or "y_true" not in joined.columns:
                continue
            mae_base = float(
                (joined[base_model] - joined["y_true"]).abs().mean()  # type: ignore[operator]
            )
            mae_rec = float(
                (joined[rc] - joined["y_true"]).abs().mean()  # type: ignore[operator]
            )
            rows.append(
                {"method": method, "base_col": base_model, "base_mae": mae_base, "reconciled_mae": mae_rec}
            )
        return pl.DataFrame(rows) if rows else pl.DataFrame(
            schema={"method": pl.Utf8, "base_col": pl.Utf8, "base_mae": pl.Float64, "reconciled_mae": pl.Float64}
        )
