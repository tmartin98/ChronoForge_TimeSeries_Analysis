"""Smoke tests — verify imports and basic package structure."""

from __future__ import annotations


def test_import_chronoforge() -> None:
    """Package must import cleanly."""
    import chronoforge

    assert chronoforge is not None


def test_version_defined() -> None:
    """__version__ must be set."""
    import chronoforge

    assert isinstance(chronoforge.__version__, str)
    assert len(chronoforge.__version__) > 0


def test_subpackages_importable() -> None:
    """All subpackages must import without error."""
    import chronoforge.evaluation  # noqa: F401
    import chronoforge.features  # noqa: F401
    import chronoforge.ingestion  # noqa: F401
    import chronoforge.models  # noqa: F401
    import chronoforge.pipelines  # noqa: F401
    import chronoforge.postprocess  # noqa: F401
    import chronoforge.storage  # noqa: F401
    import chronoforge.webapp  # noqa: F401


def test_synthetic_data_shape() -> None:
    """Synthetic helper must produce correct shape."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent.parent))
    from tests.synthetic import synthetic_hourly

    data = synthetic_hourly(n_hours=48)
    assert data.shape == (48,)


def test_synthetic_data_reproducible() -> None:
    """Same seed → same data."""
    from tests.synthetic import synthetic_hourly

    a = synthetic_hourly(seed=0)
    b = synthetic_hourly(seed=0)
    import numpy as np

    np.testing.assert_array_equal(a, b)
