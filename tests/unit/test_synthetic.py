"""Unit tests for synthetic data generator."""

from __future__ import annotations

import numpy as np
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from tests.synthetic import synthetic_hourly


def test_default_length() -> None:
    data = synthetic_hourly()
    assert len(data) == 8760


def test_custom_length() -> None:
    data = synthetic_hourly(n_hours=100)
    assert len(data) == 100


def test_no_nan() -> None:
    data = synthetic_hourly(n_hours=500)
    assert not np.any(np.isnan(data))


@pytest.mark.parametrize("seed", [0, 42, 99])
def test_different_seeds_differ(seed: int) -> None:
    a = synthetic_hourly(seed=seed)
    b = synthetic_hourly(seed=seed + 1)
    assert not np.array_equal(a, b)
