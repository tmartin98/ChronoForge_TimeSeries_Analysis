"""Unit tests for Sprint 7 — BenchmarkReporter (offline, no MLflow/disk I/O)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from chronoforge.evaluation.reporter import (
    BenchmarkReporter,
    _format_regime_table,
    _generate_recommendation,
    runs_to_leaderboard,
)


# ---------------------------------------------------------------------------
# _format_regime_table
# ---------------------------------------------------------------------------


class TestFormatRegimeTable:
    def test_empty_returns_placeholder(self) -> None:
        result = _format_regime_table({})
        assert "_No regime data available._" in result

    def test_single_model_all_regime(self) -> None:
        data = {"NaiveModel": {"all": {"mae": 1.234, "n": 100.0}}}
        result = _format_regime_table(data)
        assert "NaiveModel" in result
        assert "1.234" in result

    def test_multiple_models_all_columns_present(self) -> None:
        data = {
            "A": {"all": {"mae": 0.5, "n": 50.0}, "peak": {"mae": 0.6, "n": 10.0}},
            "B": {"all": {"mae": 0.7, "n": 50.0}},  # B has no "peak"
        }
        result = _format_regime_table(data)
        assert "Peak" in result or "peak" in result.lower()
        assert "A" in result
        assert "B" in result

    def test_missing_regime_shows_dash(self) -> None:
        data = {
            "A": {"all": {"mae": 0.5, "n": 50.0}, "peak": {"mae": 0.6, "n": 10.0}},
            "B": {"all": {"mae": 0.7, "n": 50.0}},
        }
        result = _format_regime_table(data)
        assert "—" in result  # B has no peak

    def test_all_regime_comes_first(self) -> None:
        data = {"M": {"winter": {"mae": 0.9, "n": 20.0}, "all": {"mae": 0.5, "n": 100.0}}}
        result = _format_regime_table(data)
        all_pos = result.index("All") if "All" in result else result.lower().index("all")
        winter_pos = result.lower().index("winter")
        assert all_pos < winter_pos


# ---------------------------------------------------------------------------
# _generate_recommendation
# ---------------------------------------------------------------------------


class TestGenerateRecommendation:
    def test_empty_leaderboard(self) -> None:
        result = _generate_recommendation([])
        assert "No models" in result

    def test_no_mase_metrics(self) -> None:
        result = _generate_recommendation([{"model": "M", "mase": None}])
        assert "No MASE" in result

    def test_single_model(self) -> None:
        lb = [{"model": "LightGBM", "mase": 0.42, "p95_lat_ms": 15.0}]
        result = _generate_recommendation(lb)
        assert "LightGBM" in result
        assert "0.42" in result

    def test_best_accuracy_mentioned(self) -> None:
        lb = [
            {"model": "Moirai", "mase": 0.38, "p95_lat_ms": 1100.0},
            {"model": "LightGBM", "mase": 0.42, "p95_lat_ms": 12.0},
        ]
        result = _generate_recommendation(lb)
        assert "Moirai" in result  # best accuracy

    def test_price_performance_model_mentioned(self) -> None:
        lb = [
            {"model": "FoundationModel", "mase": 0.38, "p95_lat_ms": 2000.0},
            {"model": "LightGBM", "mase": 0.40, "p95_lat_ms": 15.0},
            {"model": "Naive", "mase": 0.60, "p95_lat_ms": 1.0},
        ]
        result = _generate_recommendation(lb)
        # At least one non-FoundationModel should appear as price/performance pick
        assert "LightGBM" in result or "Naive" in result

    def test_same_model_best_and_fastest(self) -> None:
        lb = [{"model": "SuperModel", "mase": 0.30, "p95_lat_ms": 5.0}]
        result = _generate_recommendation(lb)
        assert "SuperModel" in result


# ---------------------------------------------------------------------------
# runs_to_leaderboard
# ---------------------------------------------------------------------------


class TestRunsToLeaderboard:
    def test_empty_runs(self) -> None:
        import pandas as pd

        runs = pd.DataFrame()
        result = runs_to_leaderboard(runs)
        assert result == []

    def test_extracts_metric_columns(self) -> None:
        import pandas as pd

        runs = pd.DataFrame([
            {
                "tags.mlflow.runName": "LightGBM",
                "metrics.mase": 0.42,
                "metrics.smape": 12.3,
                "metrics.rmse": 5.1,
                "metrics.crps": float("nan"),
                "metrics.wis": float("nan"),
                "metrics.cov90": float("nan"),
                "metrics.p50_lat_ms": float("nan"),
                "metrics.p95_lat_ms": float("nan"),
            }
        ])
        result = runs_to_leaderboard(runs)
        assert len(result) == 1
        assert result[0]["model"] == "LightGBM"
        assert result[0]["mase"] == pytest.approx(0.42)
        assert result[0]["crps"] is None  # NaN → None

    def test_missing_metric_column_treated_as_none(self) -> None:
        import pandas as pd

        runs = pd.DataFrame([{"tags.mlflow.runName": "M", "metrics.mase": 0.5}])
        result = runs_to_leaderboard(runs)
        assert result[0]["crps"] is None


# ---------------------------------------------------------------------------
# BenchmarkReporter.build — offline (no MLflow, no figures)
# ---------------------------------------------------------------------------


class TestBenchmarkReporterBuild:
    def test_builds_markdown_file(self) -> None:
        reporter = BenchmarkReporter(experiment_name="nonexistent_experiment_xyz")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.md"
            result = reporter.build(output_path=out, figures_dir=Path(tmp) / "figs")
            assert result == out
            assert out.exists()

    def test_output_contains_leaderboard_header(self) -> None:
        reporter = BenchmarkReporter(experiment_name="nonexistent_experiment_xyz")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.md"
            reporter.build(output_path=out, figures_dir=Path(tmp) / "figs")
            content = out.read_text(encoding="utf-8")
            assert "Leaderboard" in content

    def test_output_contains_dataset(self) -> None:
        reporter = BenchmarkReporter(
            experiment_name="nonexistent_xyz",
            dataset="Test Dataset",
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.md"
            reporter.build(output_path=out)
            content = out.read_text(encoding="utf-8")
            assert "Test Dataset" in content

    def test_output_contains_recommendation_section(self) -> None:
        reporter = BenchmarkReporter(experiment_name="nonexistent_xyz")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.md"
            reporter.build(output_path=out)
            content = out.read_text(encoding="utf-8")
            assert "Recommendation" in content

    def test_creates_parent_directories(self) -> None:
        reporter = BenchmarkReporter(experiment_name="nonexistent_xyz")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "nested" / "deep" / "report.md"
            reporter.build(output_path=out)
            assert out.exists()

    def test_dm_figure_generated_when_errors_provided(self) -> None:
        rng = np.random.default_rng(0)
        errors = {
            "ModelA": rng.normal(0, 1, 200),
            "ModelB": rng.normal(0, 2, 200),
        }
        reporter = BenchmarkReporter(experiment_name="nonexistent_xyz")
        with tempfile.TemporaryDirectory() as tmp:
            fig_dir = Path(tmp) / "figs"
            reporter.build(
                output_path=Path(tmp) / "r.md",
                figures_dir=fig_dir,
                errors_by_model=errors,
            )
            assert (fig_dir / "dm_matrix.png").exists()

    def test_mcb_figure_generated_when_mase_matrix_provided(self) -> None:
        rng = np.random.default_rng(1)
        mase_mat = rng.uniform(0.3, 0.9, (20, 3))
        reporter = BenchmarkReporter(experiment_name="nonexistent_xyz")
        with tempfile.TemporaryDirectory() as tmp:
            fig_dir = Path(tmp) / "figs"
            reporter.build(
                output_path=Path(tmp) / "r.md",
                figures_dir=fig_dir,
                mase_matrix=mase_mat,
                model_names_mcb=["X", "Y", "Z"],
            )
            assert (fig_dir / "mcb_plot.png").exists()

    def test_regime_table_rendered_in_output(self) -> None:
        regime_data = {
            "NaiveModel": {"all": {"mae": 0.5, "n": 100.0}, "peak": {"mae": 0.6, "n": 20.0}},
        }
        reporter = BenchmarkReporter(experiment_name="nonexistent_xyz")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "r.md"
            reporter.build(output_path=out, regime_data=regime_data)
            content = out.read_text(encoding="utf-8")
            assert "NaiveModel" in content
