"""Benchmark reporter: collects MLflow runs and generates a reproducible report.

Entry point::

    python -m chronoforge.evaluation.reporter \\
        --experiment chronoforge_full \\
        --output reports/benchmark_2026-05-29.md \\
        --figures-dir reports/figures

The reporter:

1. Queries MLflow for finished runs in the given experiment.
2. Builds a leaderboard sorted by ``metrics.mase``.
3. Produces a DM p-value matrix and MCB plot (saved as PNG).
4. Renders the Jinja2 Markdown template.
5. Optionally exports to PDF via WeasyPrint (``--pdf``).
"""

from __future__ import annotations

import argparse
import logging
import textwrap
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

_TEMPLATE_FILE = Path(__file__).parent / "templates" / "report.md.j2"
_CHRONOFORGE_VERSION = "0.1.0"


# ---------------------------------------------------------------------------
# MLflow helpers
# ---------------------------------------------------------------------------


def collect_runs(experiment_name: str) -> "pd.DataFrame":  # type: ignore[name-defined]
    """Fetch all FINISHED runs from an MLflow experiment.

    Parameters
    ----------
    experiment_name:
        Name of the MLflow experiment to query.

    Returns
    -------
    pandas DataFrame of runs sorted ascending by ``metrics.mase``.

    Raises
    ------
    ValueError
        If the experiment does not exist.
    """
    import mlflow  # noqa: PLC0415

    exp = mlflow.get_experiment_by_name(experiment_name)
    if exp is None:
        raise ValueError(f"MLflow experiment {experiment_name!r} not found.")

    runs = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
    )
    if runs.empty:
        log.warning("No finished runs found in experiment %r.", experiment_name)
        return runs

    if "metrics.mase" in runs.columns:
        runs = runs.sort_values("metrics.mase", na_position="last")
    return runs


def runs_to_leaderboard(runs: "pd.DataFrame") -> list[dict[str, Any]]:
    """Convert a runs DataFrame to a list of leaderboard row dicts.

    Each row has keys: ``model``, ``mase``, ``smape``, ``rmse``,
    ``crps``, ``wis``, ``cov90``, ``p50_lat_ms``, ``p95_lat_ms``.
    """
    rows = []
    metric_map = {
        "mase":       "metrics.mase",
        "smape":      "metrics.smape",
        "rmse":       "metrics.rmse",
        "crps":       "metrics.crps",
        "wis":        "metrics.wis",
        "cov90":      "metrics.cov90",
        "p50_lat_ms": "metrics.p50_lat_ms",
        "p95_lat_ms": "metrics.p95_lat_ms",
    }

    for _, row in runs.iterrows():
        model_name = (
            row.get("tags.mlflow.runName")
            or row.get("params.model_name")
            or row.get("run_id", "unknown")[:8]
        )
        entry: dict[str, Any] = {"model": model_name}
        for key, col in metric_map.items():
            val = row.get(col, float("nan"))
            entry[key] = None if (val is None or (isinstance(val, float) and np.isnan(val))) else float(val)
        rows.append(entry)
    return rows


# ---------------------------------------------------------------------------
# Regime table renderer
# ---------------------------------------------------------------------------


def _format_regime_table(regime_data: dict[str, dict[str, dict[str, float]]]) -> str:
    """Render a Markdown regime-breakdown table.

    Parameters
    ----------
    regime_data:
        ``{model_name: {regime_name: {"mae": float, "n": float}}}``
    """
    if not regime_data:
        return "_No regime data available._"

    regimes = sorted(
        {r for model_d in regime_data.values() for r in model_d},
        key=lambda x: (x != "all", x),
    )
    header = "| Model | " + " | ".join(r.capitalize() for r in regimes) + " |"
    sep = "|---|" + "---|" * len(regimes)

    lines = [header, sep]
    for model, data in regime_data.items():
        cells = [model]
        for r in regimes:
            if r in data:
                cells.append(f"{data[r]['mae']:.3f}")
            else:
                cells.append("—")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Recommendation engine
# ---------------------------------------------------------------------------


def _generate_recommendation(leaderboard: list[dict[str, Any]]) -> str:
    """Generate a data-driven recommendation text.

    Selects best accuracy model and best price/performance model
    (lowest latency among top-3 accuracy).
    """
    if not leaderboard:
        return "No models to compare."

    valid = [r for r in leaderboard if r.get("mase") is not None]
    if not valid:
        return "No MASE metrics available."

    best_acc = valid[0]
    top3 = valid[:3]
    fast_candidates = [r for r in top3 if r.get("p95_lat_ms") is not None]
    best_perf = min(fast_candidates, key=lambda r: r["p95_lat_ms"]) if fast_candidates else None

    lines = [
        f"**{best_acc['model']}** achieves the best accuracy "
        f"(MASE={best_acc['mase']:.3f}).",
    ]
    if best_perf and best_perf["model"] != best_acc["model"]:
        mase_penalty = (best_perf["mase"] - best_acc["mase"]) / best_acc["mase"] * 100
        lat_speedup = (
            best_acc["p95_lat_ms"] / best_perf["p95_lat_ms"]
            if best_acc.get("p95_lat_ms") and best_acc["p95_lat_ms"] > 0
            else None
        )
        speedup_str = f"{lat_speedup:.0f}× faster" if lat_speedup else "lower latency"
        lines.append(
            f"**{best_perf['model']}** offers best price/performance: "
            f"{speedup_str} with only {mase_penalty:+.1f}% MASE penalty."
        )
    elif best_perf:
        lines.append(
            f"**{best_perf['model']}** also has the lowest p95 latency "
            f"({best_perf['p95_lat_ms']:.0f} ms)."
        )
    return " ".join(lines)


# ---------------------------------------------------------------------------
# Main report builder
# ---------------------------------------------------------------------------


class BenchmarkReporter:
    """Orchestrates the full report generation pipeline.

    Parameters
    ----------
    experiment_name:
        MLflow experiment name.
    horizon:
        Forecast horizon in hours.
    n_origins:
        Number of walk-forward CV origins.
    season:
        Seasonal period used for MASE denominator labelling.
    dataset:
        Human-readable dataset name shown in the report header.
    """

    def __init__(
        self,
        experiment_name: str = "chronoforge_full",
        horizon: int = 24,
        n_origins: int = 90,
        season: int = 24,
        dataset: str = "ENTSO-E Hungary",
    ) -> None:
        self.experiment_name = experiment_name
        self.horizon = horizon
        self.n_origins = n_origins
        self.season = season
        self.dataset = dataset

    # ------------------------------------------------------------------

    def build(
        self,
        output_path: str | Path,
        figures_dir: str | Path | None = None,
        errors_by_model: dict[str, np.ndarray] | None = None,
        mase_matrix: np.ndarray | None = None,
        model_names_mcb: list[str] | None = None,
        regime_data: dict[str, dict[str, dict[str, float]]] | None = None,
        period_start: str = "2019-01-01",
        period_end: str = "2024-12-31",
    ) -> Path:
        """Build the full report.

        Parameters
        ----------
        output_path:
            Path for the output Markdown file.
        figures_dir:
            Directory where PNG figures are saved.  Defaults to
            ``<output_dir>/figures``.
        errors_by_model:
            ``{model_name: forecast_error_array}`` for DM matrix generation.
            If ``None``, the DM heatmap section shows placeholder text.
        mase_matrix:
            ``(n_folds, n_models)`` MASE matrix for Friedman/MCB.
            If ``None``, MCB is skipped.
        model_names_mcb:
            Model names aligned to ``mase_matrix`` columns.
        regime_data:
            ``{model: {regime: {"mae", "n"}}}`` for the regime table.
        period_start, period_end:
            Dataset period labels shown in the report header.
        """
        from jinja2 import Environment, FileSystemLoader, select_autoescape  # noqa: PLC0415

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        figures_dir = Path(figures_dir) if figures_dir else output_path.parent / "figures"
        figures_dir.mkdir(parents=True, exist_ok=True)

        # 1. Collect MLflow runs
        try:
            runs = collect_runs(self.experiment_name)
            leaderboard = runs_to_leaderboard(runs)
        except Exception as exc:  # noqa: BLE001
            log.warning("MLflow unavailable (%s) — generating stub report.", exc)
            leaderboard = []

        # 2. DM matrix figure
        dm_generated = False
        if errors_by_model and len(errors_by_model) >= 2:
            try:
                from chronoforge.evaluation.diebold_mariano import (  # noqa: PLC0415
                    dm_matrix,
                    plot_dm_heatmap,
                )

                p_mat, names = dm_matrix(errors_by_model, h=self.horizon)
                fig = plot_dm_heatmap(p_mat, names)
                fig.savefig(figures_dir / "dm_matrix.png", dpi=150, bbox_inches="tight")
                _close_fig(fig)
                dm_generated = True
                log.info("DM heatmap saved → %s", figures_dir / "dm_matrix.png")
            except Exception as exc:  # noqa: BLE001
                log.warning("DM plot failed: %s", exc)

        # 3. MCB figure
        mcb_result: dict[str, Any] = {
            "mcb_significant": False,
            "mcb_friedman_p": float("nan"),
            "mcb_friedman_stat": float("nan"),
            "mcb_cd": float("nan"),
        }
        if mase_matrix is not None and model_names_mcb:
            try:
                from chronoforge.evaluation.diebold_mariano import (  # noqa: PLC0415
                    friedman_nemenyi,
                    plot_mcb,
                )

                mcb = friedman_nemenyi(mase_matrix, model_names_mcb)
                fig = plot_mcb(mcb["avg_ranks"], mcb["model_names"], mcb["cd"])
                fig.savefig(figures_dir / "mcb_plot.png", dpi=150, bbox_inches="tight")
                _close_fig(fig)
                mcb_result = {
                    "mcb_significant": mcb["significant"],
                    "mcb_friedman_p": mcb["friedman_p"],
                    "mcb_friedman_stat": mcb["friedman_stat"],
                    "mcb_cd": mcb["cd"],
                }
                log.info("MCB plot saved → %s", figures_dir / "mcb_plot.png")
            except Exception as exc:  # noqa: BLE001
                log.warning("MCB failed: %s", exc)

        # 4. Regime table
        regime_table = _format_regime_table(regime_data or {})

        # 5. Recommendation
        recommendation = _generate_recommendation(leaderboard)

        # 6. Render Jinja2 template
        env = Environment(
            loader=FileSystemLoader(str(_TEMPLATE_FILE.parent)),
            autoescape=select_autoescape([]),
        )
        template = env.get_template(_TEMPLATE_FILE.name)

        report_md = template.render(
            date=date.today().isoformat(),
            dataset=self.dataset,
            period_start=period_start,
            period_end=period_end,
            horizon=self.horizon,
            n_origins=self.n_origins,
            season=self.season,
            version=_CHRONOFORGE_VERSION,
            leaderboard=leaderboard,
            regime_table=regime_table,
            recommendation_text=recommendation,
            **mcb_result,
        )

        output_path.write_text(report_md, encoding="utf-8")
        log.info("Report written → %s", output_path)
        return output_path

    def export_pdf(self, md_path: str | Path, pdf_path: str | Path | None = None) -> Path:
        """Convert a rendered Markdown report to PDF via WeasyPrint.

        Parameters
        ----------
        md_path:
            Path to the rendered ``.md`` file.
        pdf_path:
            Output PDF path.  Defaults to ``md_path`` with ``.pdf`` suffix.

        Returns
        -------
        Path to the generated PDF.

        Raises
        ------
        ImportError
            If ``weasyprint`` or ``markdown`` is not installed.
        """
        try:
            import markdown  # noqa: PLC0415
            from weasyprint import HTML  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "PDF export requires 'weasyprint' and 'markdown'. "
                "Install with: uv add weasyprint markdown"
            ) from exc

        md_path = Path(md_path)
        pdf_path = Path(pdf_path) if pdf_path else md_path.with_suffix(".pdf")

        md_text = md_path.read_text(encoding="utf-8")
        html_body = markdown.markdown(md_text, extensions=["tables", "fenced_code"])
        html_full = f"<html><body>{html_body}</body></html>"

        HTML(string=html_full, base_url=str(md_path.parent)).write_pdf(str(pdf_path))
        log.info("PDF exported → %s", pdf_path)
        return pdf_path


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ChronoForge benchmark report generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples
            --------
              python -m chronoforge.evaluation.reporter --experiment chronoforge_full
              python -m chronoforge.evaluation.reporter --experiment myexp --pdf
        """),
    )
    parser.add_argument(
        "--experiment", default="chronoforge_full",
        help="MLflow experiment name (default: chronoforge_full)"
    )
    parser.add_argument(
        "--output", default=None,
        help="Output .md path (default: reports/benchmark_<date>.md)"
    )
    parser.add_argument(
        "--figures-dir", default=None,
        help="Directory for PNG figures (default: <output_dir>/figures)"
    )
    parser.add_argument(
        "--horizon", type=int, default=24,
        help="Forecast horizon in hours (default: 24)"
    )
    parser.add_argument(
        "--n-origins", type=int, default=90,
        help="Number of walk-forward origins (default: 90)"
    )
    parser.add_argument(
        "--dataset", default="ENTSO-E Hungary",
        help="Dataset label for the report header"
    )
    parser.add_argument(
        "--pdf", action="store_true",
        help="Also export the report to PDF (requires weasyprint + markdown)"
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for ``python -m chronoforge.evaluation.reporter``."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    today = datetime.now(tz=timezone.utc).date().isoformat()
    output = Path(args.output) if args.output else Path(f"reports/benchmark_{today}.md")

    reporter = BenchmarkReporter(
        experiment_name=args.experiment,
        horizon=args.horizon,
        n_origins=args.n_origins,
        dataset=args.dataset,
    )
    report_path = reporter.build(
        output_path=output,
        figures_dir=args.figures_dir,
    )
    print(f"Report: {report_path}")

    if args.pdf:
        pdf_path = reporter.export_pdf(report_path)
        print(f"PDF:    {pdf_path}")


def _close_fig(fig: object) -> None:
    """Safely close a matplotlib Figure without importing at module level."""
    try:
        import matplotlib.pyplot as plt  # noqa: PLC0415
        plt.close(fig)  # type: ignore[arg-type]
    except Exception:  # noqa: BLE001
        pass


if __name__ == "__main__":
    main()
