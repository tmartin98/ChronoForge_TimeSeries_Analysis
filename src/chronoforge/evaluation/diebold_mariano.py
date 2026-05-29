"""Diebold-Mariano test and MCB (Multiple Comparisons with the Best) analysis.

References
----------
* Diebold & Mariano (1995). "Comparing Predictive Accuracy".
* Nemenyi (1963). Post-hoc test after Friedman rank test.
* scikit-posthocs: https://scikit-posthocs.readthedocs.io/
"""

from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)

# Loss functions for DM test
_LOSS_FUNCTIONS = frozenset({"mse", "mae"})


# ---------------------------------------------------------------------------
# Diebold-Mariano test
# ---------------------------------------------------------------------------


def diebold_mariano(
    e1: np.ndarray,
    e2: np.ndarray,
    h: int = 1,
    loss: str = "mse",
) -> tuple[float, float]:
    """Two-sided Diebold-Mariano test for equal predictive accuracy.

    Computes the DM statistic using a Newey-West HAC variance estimator
    to account for autocorrelation in the loss differential series.

    Parameters
    ----------
    e1, e2:
        Forecast error arrays ``y_true - y_pred`` for models 1 and 2.
        Both must have the same length n.
    h:
        Forecast horizon (used to determine Newey-West lag truncation).
        For 1-step ahead use ``h=1``; for multi-step use the actual horizon.
    loss:
        Loss function: ``"mse"`` (default) or ``"mae"``.

    Returns
    -------
    (dm_stat, p_value)
        ``dm_stat > 0`` means model 1 is less accurate.
        ``p_value`` is two-sided; reject H₀ (equal accuracy) at chosen α.

    Raises
    ------
    ValueError
        If e1 and e2 have different lengths or an unknown loss is given.
    """
    if loss not in _LOSS_FUNCTIONS:
        raise ValueError(f"loss must be one of {sorted(_LOSS_FUNCTIONS)!r}, got {loss!r}")

    e1 = np.asarray(e1, dtype=float)
    e2 = np.asarray(e2, dtype=float)

    if len(e1) != len(e2):
        raise ValueError(
            f"e1 and e2 must have equal length, got {len(e1)} vs {len(e2)}."
        )

    if loss == "mse":
        d = e1 ** 2 - e2 ** 2
    else:  # mae
        d = np.abs(e1) - np.abs(e2)

    n = len(d)
    d_mean = d.mean()

    # Newey-West HAC variance (lag truncation = h - 1)
    gamma_0 = np.var(d, ddof=0)
    var_nw = gamma_0
    for k in range(1, h):
        gamma_k = float(np.mean((d[k:] - d_mean) * (d[:-k] - d_mean)))
        var_nw += 2.0 * (1.0 - k / h) * gamma_k

    if var_nw <= 0.0:
        log.warning(
            "Newey-West variance non-positive (%.4e). Falling back to sample variance.",
            var_nw,
        )
        var_nw = max(gamma_0, 1e-12)

    dm_stat = d_mean / np.sqrt(var_nw / n)

    from scipy import stats  # noqa: PLC0415

    p_value = float(2.0 * (1.0 - stats.norm.cdf(abs(dm_stat))))
    return float(dm_stat), p_value


def dm_matrix(
    errors: dict[str, np.ndarray],
    h: int = 1,
    loss: str = "mse",
) -> tuple[np.ndarray, list[str]]:
    """Pairwise DM p-value matrix for all model pairs.

    Parameters
    ----------
    errors:
        Mapping from model name to forecast error array.
    h:
        Forecast horizon.
    loss:
        ``"mse"`` or ``"mae"``.

    Returns
    -------
    (p_matrix, model_names)
        ``p_matrix[i, j]`` is the two-sided DM p-value for the pair
        ``(model_names[i], model_names[j])``.  Diagonal is ``np.nan``.
    """
    names = list(errors.keys())
    k = len(names)
    p_mat = np.full((k, k), np.nan)

    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            _, p = diebold_mariano(errors[names[i]], errors[names[j]], h=h, loss=loss)
            p_mat[i, j] = p

    return p_mat, names


# ---------------------------------------------------------------------------
# MCB — Multiple Comparisons with the Best
# ---------------------------------------------------------------------------


def friedman_nemenyi(
    errors_matrix: np.ndarray,
    model_names: list[str],
    alpha: float = 0.05,
) -> dict[str, object]:
    """Friedman test + Nemenyi post-hoc for MCB analysis.

    Parameters
    ----------
    errors_matrix:
        Array of shape ``(n_folds, n_models)`` with per-fold metric values
        (e.g. MASE per walk-forward origin).  Lower = better.
    model_names:
        List of model names, length must equal ``errors_matrix.shape[1]``.
    alpha:
        Significance level for the Friedman test.

    Returns
    -------
    dict with keys:
        * ``"avg_ranks"`` — average rank per model (lower = better).
        * ``"friedman_stat"`` — Friedman chi-squared statistic.
        * ``"friedman_p"`` — Friedman p-value.
        * ``"nemenyi_p"`` — pairwise Nemenyi p-value matrix
          (None if Friedman is not significant).
        * ``"significant"`` — True if Friedman p < alpha.
        * ``"model_names"`` — echo of input names.
        * ``"cd"`` — critical difference at alpha (Nemenyi, two-sided).
    """
    import scikit_posthocs as sp  # noqa: PLC0415
    from scipy import stats  # noqa: PLC0415

    n_folds, n_models = errors_matrix.shape
    if len(model_names) != n_models:
        raise ValueError(
            f"model_names length {len(model_names)} != errors_matrix columns {n_models}."
        )

    # Rank within each fold (rank 1 = best = lowest error)
    ranks = np.apply_along_axis(
        lambda row: len(row) + 1 - row.argsort().argsort(),
        axis=1,
        arr=errors_matrix,
    )
    avg_ranks = ranks.mean(axis=0)

    # Friedman test
    f_stat, f_p = stats.friedmanchisquare(*[errors_matrix[:, j] for j in range(n_models)])

    nemenyi_p = None
    if f_p < alpha:
        # sp.posthoc_nemenyi_friedman expects (n_folds, n_models)
        nemenyi_p = sp.posthoc_nemenyi_friedman(errors_matrix).values  # ndarray

    # Critical difference (Nemenyi, two-sided, based on studentised range)
    # CD = q_alpha * sqrt(k(k+1) / (6n))
    q_crit = _nemenyi_critical_value(n_models, alpha)
    cd = q_crit * np.sqrt(n_models * (n_models + 1) / (6.0 * n_folds))

    return {
        "avg_ranks": avg_ranks.tolist(),
        "friedman_stat": float(f_stat),
        "friedman_p": float(f_p),
        "nemenyi_p": nemenyi_p,
        "significant": bool(f_p < alpha),
        "model_names": model_names,
        "cd": float(cd),
    }


def _nemenyi_critical_value(k: int, alpha: float) -> float:
    """Approximate critical value for Nemenyi test (Demšar, 2006 table)."""
    # Commonly used q_alpha values for two-sided Nemenyi (α=0.05, 0.10)
    _table_05 = {2: 1.960, 3: 2.344, 4: 2.569, 5: 2.728, 6: 2.850,
                 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}
    _table_10 = {2: 1.645, 3: 2.052, 4: 2.291, 5: 2.459, 6: 2.589,
                 7: 2.693, 8: 2.780, 9: 2.855, 10: 2.920}
    table = _table_05 if alpha <= 0.05 else _table_10
    k_clamped = max(2, min(k, 10))
    return float(table.get(k_clamped, table[10]))


# ---------------------------------------------------------------------------
# DM heatmap (matplotlib figure, returned — caller saves or shows)
# ---------------------------------------------------------------------------


def plot_dm_heatmap(
    p_matrix: np.ndarray,
    model_names: list[str],
    alpha: float = 0.05,
    title: str = "Diebold-Mariano p-values",
) -> "object":
    """Render a DM p-value heatmap and return the matplotlib Figure.

    Parameters
    ----------
    p_matrix:
        Square matrix of DM p-values (diagonal = nan).
    model_names:
        Row/column labels.
    alpha:
        Significance threshold — cells below are highlighted.
    title:
        Figure title.

    Returns
    -------
    matplotlib.figure.Figure
        Caller is responsible for saving or displaying.
    """
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")  # headless — safe in CI
    import matplotlib.pyplot as plt  # noqa: PLC0415
    import seaborn as sns  # noqa: PLC0415

    k = len(model_names)
    mask = np.isnan(p_matrix)
    annot = np.full((k, k), "", dtype=object)
    for i in range(k):
        for j in range(k):
            if not np.isnan(p_matrix[i, j]):
                val = p_matrix[i, j]
                star = "*" if val < alpha else ""
                annot[i, j] = f"{val:.2f}{star}"

    fig, ax = plt.subplots(figsize=(max(6, k), max(5, k - 1)))
    sns.heatmap(
        p_matrix,
        annot=annot,
        fmt="",
        mask=mask,
        cmap="RdYlGn_r",
        vmin=0.0,
        vmax=1.0,
        xticklabels=model_names,
        yticklabels=model_names,
        ax=ax,
        linewidths=0.5,
    )
    ax.set_title(title)
    ax.set_xlabel("Model 2 (baseline)")
    ax.set_ylabel("Model 1 (challenger)")
    plt.tight_layout()
    return fig


def plot_mcb(
    avg_ranks: list[float],
    model_names: list[str],
    cd: float,
    title: str = "MCB — Average Ranks ± Critical Difference",
) -> "object":
    """Render an MCB (critical difference) plot and return the Figure.

    Parameters
    ----------
    avg_ranks:
        Average Friedman ranks per model (lower = better).
    model_names:
        Model labels, same order as avg_ranks.
    cd:
        Critical difference (from ``friedman_nemenyi()``).
    title:
        Figure title.
    """
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    sorted_pairs = sorted(zip(avg_ranks, model_names))
    ranks_s, names_s = zip(*sorted_pairs)

    fig, ax = plt.subplots(figsize=(8, max(3, len(model_names) * 0.5)))
    y_pos = np.arange(len(names_s))
    ax.barh(y_pos, ranks_s, xerr=cd / 2.0, align="center", alpha=0.7,
            error_kw={"elinewidth": 1.5, "capsize": 4})
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names_s)
    ax.set_xlabel("Average Rank (lower = better)")
    ax.set_title(title)
    ax.invert_yaxis()
    plt.tight_layout()
    return fig
