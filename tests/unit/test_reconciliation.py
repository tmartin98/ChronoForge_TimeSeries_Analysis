"""Unit tests for Sprint 6 — Hierarchical Reconciliation.

All tests use synthetic in-memory data; no network, no files.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pytest

from chronoforge.postprocess.reconciliation import (
    HierarchicalReconciler,
    NHL_HIERARCHY_SPEC,
    aggregate_hierarchy,
    build_nhl_hierarchy,
    get_nhl_teams_df,
    validate_summing_matrix,
)

# ---------------------------------------------------------------------------
# Helpers — tiny 4-team hierarchy (2 divisions × 2 teams)
# ---------------------------------------------------------------------------

_TEAMS = ["TOR", "BOS", "EDM", "CGY"]
_DIVS = {"TOR": "ATL", "BOS": "ATL", "EDM": "PAC", "CGY": "PAC"}
_CONFS = {"TOR": "EAST", "BOS": "EAST", "EDM": "WEST", "CGY": "WEST"}

_MINI_SPEC: list[list[str]] = [
    ["conference"],
    ["conference", "division"],
    ["conference", "division", "team"],
]


def _make_bottom_df(n_periods: int = 10, seed: int = 0) -> pd.DataFrame:
    """Synthetic bottom-level DataFrame for aggregate_hierarchy()."""
    rng = np.random.default_rng(seed)
    records = []
    for team in _TEAMS:
        for i in range(n_periods):
            records.append(
                {
                    "conference": _CONFS[team],
                    "division": _DIVS[team],
                    "team": team,
                    "ds": pd.Timestamp("2023-01-01") + pd.Timedelta(days=i),
                    "y": float(rng.normal(50, 5)),
                }
            )
    return pd.DataFrame(records)


def _make_hierarchy(n_periods: int = 10):
    """Return (Y_df, S_df, tags) from the mini hierarchy."""
    df = _make_bottom_df(n_periods=n_periods)
    return aggregate_hierarchy(df, _MINI_SPEC)


# ---------------------------------------------------------------------------
# NHL teams DataFrame
# ---------------------------------------------------------------------------


class TestGetNhlTeamsDf:
    def test_returns_polars_dataframe(self) -> None:
        df = get_nhl_teams_df()
        assert isinstance(df, pl.DataFrame)

    def test_has_32_teams(self) -> None:
        df = get_nhl_teams_df()
        assert len(df) == 32

    def test_expected_columns(self) -> None:
        df = get_nhl_teams_df()
        assert {"team", "division", "conference"}.issubset(set(df.columns))

    def test_all_conferences_east_west(self) -> None:
        df = get_nhl_teams_df()
        confs = set(df["conference"].to_list())
        assert confs == {"EAST", "WEST"}

    def test_four_divisions(self) -> None:
        df = get_nhl_teams_df()
        divs = set(df["division"].to_list())
        assert len(divs) == 4


class TestBuildNhlHierarchy:
    def test_adds_league_column(self) -> None:
        df = get_nhl_teams_df()
        result = build_nhl_hierarchy(df)
        assert "league" in result.columns

    def test_league_column_is_nhl(self) -> None:
        df = get_nhl_teams_df()
        result = build_nhl_hierarchy(df)
        assert (result["league"] == "NHL").all()

    def test_original_columns_preserved(self) -> None:
        df = get_nhl_teams_df()
        result = build_nhl_hierarchy(df)
        for col in ["team", "division", "conference"]:
            assert col in result.columns


# ---------------------------------------------------------------------------
# aggregate_hierarchy
# ---------------------------------------------------------------------------


class TestAggregateHierarchy:
    def test_returns_three_outputs(self) -> None:
        Y_df, S_df, tags = _make_hierarchy(n_periods=5)
        assert Y_df is not None
        assert S_df is not None
        assert isinstance(tags, dict)

    def test_S_bottom_series_count(self) -> None:
        _, S_df, _ = _make_hierarchy(n_periods=5)
        # 4 bottom-level teams
        assert S_df.shape[1] == 4

    def test_S_total_series_count(self) -> None:
        _, S_df, _ = _make_hierarchy(n_periods=5)
        # 2 conferences + 2 divisions + 4 teams = 8 rows
        assert S_df.shape[0] == 8

    def test_Y_df_has_correct_rows(self) -> None:
        n = 6
        Y_df, _, _ = _make_hierarchy(n_periods=n)
        # 8 series × 6 periods = 48 rows
        assert len(Y_df) == 8 * n

    def test_accepts_polars_input(self) -> None:
        df = _make_bottom_df(n_periods=3)
        Y_df, S_df, tags = aggregate_hierarchy(pl.from_pandas(df), _MINI_SPEC)
        assert S_df.shape[1] == 4

    def test_tags_keys_match_spec_levels(self) -> None:
        _, _, tags = _make_hierarchy(n_periods=3)
        assert "conference" in tags
        assert "conference/division" in tags
        assert "conference/division/team" in tags


# ---------------------------------------------------------------------------
# validate_summing_matrix
# ---------------------------------------------------------------------------


class TestValidateSummingMatrix:
    def test_consistent_S_returns_true(self) -> None:
        Y_df, S_df, _ = _make_hierarchy(n_periods=5)
        ts = Y_df["ds"].iloc[0]
        Y_slice = Y_df[Y_df["ds"] == ts]["y"]
        Y_slice.index = Y_df[Y_df["ds"] == ts].index  # keep unique_id index
        bottom_ids = list(S_df.columns)
        agg_ids = list(S_df.index)
        Y_bottom = Y_slice.loc[bottom_ids]
        Y_agg = Y_slice.loc[agg_ids]
        assert validate_summing_matrix(S_df, Y_bottom, Y_agg) is True

    def test_inconsistent_S_returns_false(self) -> None:
        _, S_df, _ = _make_hierarchy(n_periods=5)
        bottom_ids = list(S_df.columns)
        agg_ids = list(S_df.index)
        Y_bottom = pd.Series(np.ones(len(bottom_ids)), index=bottom_ids)
        # Deliberately wrong aggregated values
        Y_agg = pd.Series(np.zeros(len(agg_ids)), index=agg_ids)
        assert validate_summing_matrix(S_df, Y_bottom, Y_agg) is False


# ---------------------------------------------------------------------------
# HierarchicalReconciler — construction
# ---------------------------------------------------------------------------


class TestHierarchicalReconcilerConstruction:
    def test_unknown_method_raises_at_init(self) -> None:
        with pytest.raises(ValueError, match="Unknown"):
            HierarchicalReconciler(methods=["bad_method"])  # type: ignore[list-item]

    def test_multiple_unknown_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown"):
            HierarchicalReconciler(methods=["mint_ols", "nonsense"])  # type: ignore[list-item]

    def test_default_methods_accepted(self) -> None:
        rec = HierarchicalReconciler()
        assert "bottom_up" in rec.methods
        assert "mint_shrink" in rec.methods

    def test_single_valid_method(self) -> None:
        rec = HierarchicalReconciler(methods=["bottom_up"])
        assert rec.methods == ["bottom_up"]


# ---------------------------------------------------------------------------
# HierarchicalReconciler — fit / reconcile
# ---------------------------------------------------------------------------


class TestHierarchicalReconcilerReconcile:
    def test_reconcile_before_fit_raises(self) -> None:
        rec = HierarchicalReconciler(methods=["bottom_up"])
        dummy = pd.DataFrame({"ds": [], "Naive": []})
        with pytest.raises(RuntimeError, match="fit"):
            rec.reconcile(dummy)

    def test_fit_returns_self(self) -> None:
        Y_df, S_df, tags = _make_hierarchy()
        rec = HierarchicalReconciler(methods=["bottom_up"])
        result = rec.fit(Y_df, S_df, tags)
        assert result is rec

    def test_bottom_up_returns_polars_df(self) -> None:
        Y_df, S_df, tags = _make_hierarchy(n_periods=15)
        rec = HierarchicalReconciler(methods=["bottom_up"])
        rec.fit(Y_df, S_df, tags)
        Y_hat_df = Y_df.copy()
        Y_hat_df["Naive"] = Y_hat_df["y"] + np.random.default_rng(0).normal(0, 1, len(Y_hat_df))
        Y_hat_df = Y_hat_df.drop(columns="y")
        result = rec.reconcile(Y_hat_df)
        assert isinstance(result, pl.DataFrame)

    def test_bottom_up_adds_reconciled_column(self) -> None:
        Y_df, S_df, tags = _make_hierarchy(n_periods=15)
        rec = HierarchicalReconciler(methods=["bottom_up"])
        rec.fit(Y_df, S_df, tags)
        Y_hat_df = Y_df.copy()
        Y_hat_df["Naive"] = Y_hat_df["y"] + 1.0
        Y_hat_df = Y_hat_df.drop(columns="y")
        result = rec.reconcile(Y_hat_df)
        # Should have a "Naive/BottomUp" column
        assert any("BottomUp" in c for c in result.columns)

    def test_mint_shrink_adds_reconciled_column(self) -> None:
        # MinTrace (covariance-based) needs Y_df to include in-sample predictions
        # as a named column alongside actuals ('y').
        Y_df, S_df, tags = _make_hierarchy(n_periods=20)
        rec = HierarchicalReconciler(methods=["mint_shrink"])
        rec.fit(Y_df, S_df, tags)
        rng = np.random.default_rng(1)
        Y_hat_df = Y_df.drop(columns="y").copy()
        Y_hat_df["Naive"] = Y_df["y"] + rng.normal(0, 2, len(Y_df))
        # Augment Y_df with in-sample predictions (required by MinTrace covariance estimation)
        Y_df_aug = Y_df.copy()
        Y_df_aug["Naive"] = Y_hat_df["Naive"]
        result = rec.reconcile(Y_hat_df, Y_df=Y_df_aug)
        assert any("MinTrace" in c for c in result.columns)

    def test_multiple_methods_add_multiple_columns(self) -> None:
        Y_df, S_df, tags = _make_hierarchy(n_periods=20)
        rec = HierarchicalReconciler(methods=["bottom_up", "mint_ols"])
        rec.fit(Y_df, S_df, tags)
        Y_hat_df = Y_df.copy()
        Y_hat_df["Model"] = Y_hat_df["y"] + np.random.default_rng(2).normal(0, 1, len(Y_hat_df))
        Y_hat_df = Y_hat_df.drop(columns="y")
        result = rec.reconcile(Y_hat_df)
        rec_cols = [c for c in result.columns if "/" in c]
        assert len(rec_cols) >= 2

    def test_result_has_unique_id_column(self) -> None:
        Y_df, S_df, tags = _make_hierarchy(n_periods=10)
        rec = HierarchicalReconciler(methods=["bottom_up"])
        rec.fit(Y_df, S_df, tags)
        Y_hat_df = Y_df.copy()
        Y_hat_df["Naive"] = Y_hat_df["y"]
        Y_hat_df = Y_hat_df.drop(columns="y")
        result = rec.reconcile(Y_hat_df)
        assert "unique_id" in result.columns

    def test_result_has_ds_column(self) -> None:
        Y_df, S_df, tags = _make_hierarchy(n_periods=10)
        rec = HierarchicalReconciler(methods=["bottom_up"])
        rec.fit(Y_df, S_df, tags)
        Y_hat_df = Y_df.copy()
        Y_hat_df["Naive"] = 50.0
        Y_hat_df = Y_hat_df.drop(columns="y")
        result = rec.reconcile(Y_hat_df)
        assert "ds" in result.columns


# ---------------------------------------------------------------------------
# NHL_HIERARCHY_SPEC constant
# ---------------------------------------------------------------------------


class TestNhlHierarchySpec:
    def test_spec_has_three_levels(self) -> None:
        assert len(NHL_HIERARCHY_SPEC) == 3

    def test_bottom_level_includes_team(self) -> None:
        assert "team" in NHL_HIERARCHY_SPEC[-1]
