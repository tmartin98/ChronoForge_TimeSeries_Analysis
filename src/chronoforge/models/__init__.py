"""ChronoForge model registry.

Usage
-----
    from chronoforge.models import get_forecaster

    model = get_forecaster("naive")
    model = get_forecaster("lgbm")
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from chronoforge.models.base import BaseForecaster

# ---------------------------------------------------------------------------
# Lazy registry — heavy models are imported only on first request
# ---------------------------------------------------------------------------

_REGISTRY: dict[str, str] = {
    # name → "module:ClassName"
    "naive": "chronoforge.models.naive:NaiveForecaster",
    "seasonal_naive": "chronoforge.models.naive:SeasonalNaiveForecaster",
    "lgbm": "chronoforge.models.lgbm:LightGBMForecaster",
    "auto_arima": "chronoforge.models.statsforecast_models:AutoARIMAForecaster",
    "auto_ets": "chronoforge.models.statsforecast_models:AutoETSForecaster",
    "nbeats": "chronoforge.models.nbeats_model:NBEATSForecaster",
    "nhits": "chronoforge.models.nbeats_model:NHITSForecaster",
    "patchtst": "chronoforge.models.patchtst_model:PatchTSTForecaster",
    "tft": "chronoforge.models.tft_model:TFTForecaster",
    "chronos": "chronoforge.models.chronos_adapter:ChronosForecaster",
    "moirai": "chronoforge.models.moirai_adapter:MoiraiForecaster",
    "timesfm": "chronoforge.models.timesfm_adapter:TimesFMForecaster",
    "timegpt": "chronoforge.models.timegpt_adapter:TimeGPTForecaster",
}

#: Human-readable display names for the UI
MODEL_DISPLAY_NAMES: dict[str, str] = {
    "naive": "Naïve",
    "seasonal_naive": "Seasonal Naïve (24h)",
    "lgbm": "LightGBM",
    "auto_arima": "AutoARIMA",
    "auto_ets": "AutoETS",
    "nbeats": "N-BEATS",
    "nhits": "N-HiTS",
    "patchtst": "PatchTST",
    "tft": "TFT",
    "chronos": "Chronos (Amazon)",
    "moirai": "Moirai (Salesforce)",
    "timesfm": "TimesFM (Google)",
    "timegpt": "TimeGPT (Nixtla)",
}


def list_model_names() -> list[str]:
    """Return all registered model keys."""
    return list(_REGISTRY.keys())


def get_forecaster(name: str) -> "BaseForecaster":
    """Instantiate and return a fresh forecaster by registry key.

    Parameters
    ----------
    name:
        Registry key, e.g. ``"naive"``, ``"lgbm"``, ``"chronos"``.

    Raises
    ------
    ValueError
        If *name* is not in the registry.
    ImportError
        If the model's optional dependencies are not installed.
    """
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY))
        raise ValueError(
            f"Unknown model {name!r}. Available: {available}."
        )
    module_path, class_name = _REGISTRY[name].split(":")
    import importlib
    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)
    return cls()


@lru_cache(maxsize=8)
def get_forecaster_cached(name: str) -> "BaseForecaster":
    """Like :func:`get_forecaster` but caches the loaded instance.

    Use this in the webapp to avoid reloading large models on every request.
    Foundation models can take 10–60 s to load; caching is critical.
    """
    return get_forecaster(name)

