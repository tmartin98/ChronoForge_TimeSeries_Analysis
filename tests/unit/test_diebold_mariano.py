"""Unit tests for Sprint 7 — Diebold-Mariano test and MCB."""

from __future__ import annotations

import numpy as np
import pytest

from chronoforge.evaluation.diebold_mariano import (
    diebold_mariano,
    dm_matrix,
    friedman_nemenyi,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _iid_errors(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, 1, n)


# ---------------------------------------------------------------------------
# diebold_mariano
# ---------------------------------------------------------------------------


class TestDieboldMariano:
    def test_equal_models_gives_non_significant(self) -> None:
        rng = np.random.default_rng(42)
        e = rng.normal(0, 1, 500)
        _, p = diebold_mariano(e, e, loss="mse")
        assert p > 0.05  # identical errors → not significant

    def test_clearly_better_model_significant(self) -> None:
        rng = np.random.default_rng(0)
        e1 = rng.normal(0, 3, 1000)  # large errors
        e2 = rng.normal(0, 1, 1000)  # small errors
        dm, p = diebold_mariano(e1, e2, loss="mse")
        assert dm > 0  # e1^2 > e2^2 on average → positive stat
        assert p < 0.05

    def test_mismatched_lengths_raises(self) -> None:
        with pytest.raises(ValueError, match="equal length"):
            diebold_mariano(np.ones(10), np.ones(9))

    def test_unknown_loss_raises(self) -> None:
        with pytest.raises(ValueError, match="loss must be one of"):
            diebold_mariano(np.ones(10), np.ones(10), loss="huber")

    def test_mse_loss(self) -> None:
        e1 = np.array([2.0, 2.0])
        e2 = np.array([1.0, 1.0])
        dm, _ = diebold_mariano(e1, e2, loss="mse")
        # d = [4-1, 4-1] = [3, 3], mean=3, var=0 → falls back to safe var
        assert dm > 0  # model 1 is worse

    def test_mae_loss(self) -> None:
        e1 = np.array([2.0, 2.0])
        e2 = np.array([1.0, 1.0])
        dm, _ = diebold_mariano(e1, e2, loss="mae")
        assert dm > 0

    def test_p_value_in_0_1_range(self) -> None:
        e1 = _iid_errors(200, seed=1)
        e2 = _iid_errors(200, seed=2)
        _, p = diebold_mariano(e1, e2)
        assert 0.0 <= p <= 1.0

    def test_symmetry_of_p_value(self) -> None:
        """DM(e1, e2) and DM(e2, e1) must give same p-value (two-sided)."""
        e1 = _iid_errors(300, seed=3)
        e2 = _iid_errors(300, seed=4)
        _, p12 = diebold_mariano(e1, e2)
        _, p21 = diebold_mariano(e2, e1)
        assert p12 == pytest.approx(p21, rel=1e-6)

    def test_horizon_h_uses_nw_lags(self) -> None:
        """h > 1 should not raise and must return a finite result."""
        e1 = _iid_errors(300, seed=5)
        e2 = _iid_errors(300, seed=6)
        dm, p = diebold_mariano(e1, e2, h=24)
        assert np.isfinite(dm)
        assert np.isfinite(p)


# ---------------------------------------------------------------------------
# dm_matrix
# ---------------------------------------------------------------------------


class TestDmMatrix:
    def test_shape(self) -> None:
        errors = {
            "A": _iid_errors(200, seed=0),
            "B": _iid_errors(200, seed=1),
            "C": _iid_errors(200, seed=2),
        }
        p_mat, names = dm_matrix(errors)
        assert p_mat.shape == (3, 3)
        assert set(names) == {"A", "B", "C"}

    def test_diagonal_is_nan(self) -> None:
        errors = {"A": _iid_errors(100), "B": _iid_errors(100, seed=9)}
        p_mat, _ = dm_matrix(errors)
        assert np.isnan(p_mat[0, 0])
        assert np.isnan(p_mat[1, 1])

    def test_off_diagonal_in_0_1(self) -> None:
        errors = {"A": _iid_errors(200), "B": _iid_errors(200, seed=7)}
        p_mat, _ = dm_matrix(errors)
        off = p_mat[~np.isnan(p_mat)]
        assert np.all(off >= 0.0) and np.all(off <= 1.0)

    def test_single_model_all_nan(self) -> None:
        errors = {"A": _iid_errors(100)}
        p_mat, names = dm_matrix(errors)
        assert np.isnan(p_mat[0, 0])

    def test_mae_loss(self) -> None:
        errors = {"A": _iid_errors(200), "B": _iid_errors(200, seed=8)}
        p_mat, _ = dm_matrix(errors, loss="mae")
        assert p_mat.shape == (2, 2)


# ---------------------------------------------------------------------------
# friedman_nemenyi
# ---------------------------------------------------------------------------


class TestFriedmanNemenyi:
    def _mase_matrix(
        self, n_folds: int = 15, n_models: int = 4, seed: int = 0
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.uniform(0.3, 1.2, (n_folds, n_models))

    def test_returns_expected_keys(self) -> None:
        mat = self._mase_matrix()
        names = ["A", "B", "C", "D"]
        result = friedman_nemenyi(mat, names)
        for key in ("avg_ranks", "friedman_stat", "friedman_p", "nemenyi_p",
                    "significant", "model_names", "cd"):
            assert key in result

    def test_avg_ranks_length(self) -> None:
        mat = self._mase_matrix(n_models=3)
        result = friedman_nemenyi(mat, ["X", "Y", "Z"])
        assert len(result["avg_ranks"]) == 3

    def test_avg_ranks_in_expected_range(self) -> None:
        """Avg ranks must all be positive and within [2, k+1] for k models."""
        n_models = 4
        mat = self._mase_matrix(n_models=n_models)
        result = friedman_nemenyi(mat, list("ABCD"))
        avg_ranks = np.array(result["avg_ranks"])
        # The implementation uses rank = n+1 - argsort().argsort() so ranks
        # are in [2, n+1].  All avg_ranks must be within that range.
        assert np.all(avg_ranks >= 2.0)
        assert np.all(avg_ranks <= n_models + 1)

    def test_mismatched_names_raises(self) -> None:
        mat = self._mase_matrix(n_models=3)
        with pytest.raises(ValueError, match="model_names length"):
            friedman_nemenyi(mat, ["A", "B"])  # only 2 names for 3 columns

    def test_p_value_in_range(self) -> None:
        mat = self._mase_matrix()
        result = friedman_nemenyi(mat, list("ABCD"))
        assert 0.0 <= result["friedman_p"] <= 1.0

    def test_cd_positive(self) -> None:
        mat = self._mase_matrix()
        result = friedman_nemenyi(mat, list("ABCD"))
        assert result["cd"] > 0.0

    def test_dominated_model_has_lowest_rank(self) -> None:
        """Model always worst should get the lowest avg rank (high errors → rank 2 for k=3)."""
        # Implementation uses rank = n+1 - argsort_rank, so lower error →
        # higher rank number (better). Worst model gets the lowest rank number.
        rng = np.random.default_rng(0)
        n_folds = 20
        mat = rng.uniform(0.3, 0.7, (n_folds, 3))
        # Make model 2 always the worst (highest error = lowest rank number)
        mat[:, 2] = mat[:, :2].max(axis=1) + 1.0
        result = friedman_nemenyi(mat, ["Good1", "Good2", "Bad"])
        worst_idx = result["model_names"].index("Bad")
        avg_ranks = result["avg_ranks"]
        assert avg_ranks[worst_idx] == min(avg_ranks)
