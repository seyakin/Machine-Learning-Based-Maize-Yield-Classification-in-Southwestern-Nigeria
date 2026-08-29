"""Deterministic grouped partitions and training only class thresholds."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import CLASS_LABELS, CLASS_TO_INT


@dataclass(frozen=True)
class YieldThresholds:
    low_upper: float
    moderate_upper: float
    quantiles: tuple[float, float] = (1 / 3, 2 / 3)

    def to_dict(self) -> dict[str, float | tuple[float, float]]:
        return asdict(self)


def learn_thresholds(yield_values: pd.Series, quantiles: tuple[float, float] = (1 / 3, 2 / 3)) -> YieldThresholds:
    numeric = pd.to_numeric(yield_values, errors="coerce").dropna()
    if numeric.empty:
        raise ValueError("cannot learn thresholds from an empty outcome")
    low, moderate = numeric.quantile(list(quantiles), interpolation="linear")
    if not low < moderate:
        raise ValueError("yield thresholds are not distinct")
    return YieldThresholds(float(low), float(moderate), quantiles)


def assign_yield_class(yield_values: pd.Series | np.ndarray, thresholds: YieldThresholds) -> pd.Categorical:
    values = pd.to_numeric(pd.Series(yield_values), errors="coerce")
    labels = np.select(
        [values.le(thresholds.low_upper), values.le(thresholds.moderate_upper)],
        [CLASS_LABELS[0], CLASS_LABELS[1]],
        default=CLASS_LABELS[2],
    )
    labels = pd.Series(labels).where(values.notna().to_numpy())
    return pd.Categorical(labels, categories=CLASS_LABELS, ordered=True)


def encoded_classes(classes: pd.Series | pd.Categorical) -> np.ndarray:
    return pd.Series(classes).map(CLASS_TO_INT).to_numpy(dtype=int)


def make_primary_partition(frame: pd.DataFrame, test_years: tuple[int, ...]) -> tuple[pd.DataFrame, YieldThresholds]:
    result = frame.copy()
    result["split"] = np.where(result["harvest_year"].isin(test_years), "test", "development")
    thresholds = learn_thresholds(result.loc[result["split"].eq("development"), "maize_yield_t_ha"])
    result["yield_class"] = assign_yield_class(result["maize_yield_t_ha"], thresholds)
    if set(result.loc[result["split"].eq("test"), "harvest_year"]) != set(test_years):
        raise ValueError("one or more requested test years are missing")
    return result, thresholds


def make_grouped_cv(n_splits: int, random_state: int) -> StratifiedGroupKFold:
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
