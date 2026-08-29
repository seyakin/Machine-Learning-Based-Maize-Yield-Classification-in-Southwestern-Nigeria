"""Leakage safe transformations and explicit data quality checks."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import CORE_FEATURES

PHYSICAL_RANGES = {
    "nitrogen": (0.0, 15.0),
    "phosphorus": (0.0, 250.0),
    "potassium": (0.0, 1500.0),
    "temperature": (10.0, 45.0),
    "humidity": (0.0, 100.0),
    "soil_ph": (3.0, 10.0),
    "rainfall": (0.0, 4000.0),
}


def build_preprocessor(
    specification: str,
    scale_numeric: bool,
    numeric_features: Sequence[str] = CORE_FEATURES,
) -> ColumnTransformer:
    if specification not in {"core", "extended", "soil_only", "climate_only"}:
        raise ValueError("unsupported feature specification")
    numeric_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=True))
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    transformers: list[tuple[str, object, list[str]]] = [
        ("numeric", Pipeline(numeric_steps), list(numeric_features))
    ]
    if specification == "extended":
        transformers.append(
            (
                "state",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                ["state"],
            )
        )
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def missingness_table(frame: pd.DataFrame) -> pd.DataFrame:
    counts = frame.isna().sum()
    return pd.DataFrame(
        {
            "variable": counts.index,
            "missing_count": counts.values.astype(int),
            "missing_percent": (counts.values / max(len(frame), 1) * 100).round(3),
        }
    ).sort_values(["missing_count", "variable"], ascending=[False, True]).reset_index(drop=True)


def physical_range_flags(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for variable, (minimum, maximum) in PHYSICAL_RANGES.items():
        if variable not in frame:
            continue
        numeric = pd.to_numeric(frame[variable], errors="coerce")
        for index in numeric.index[numeric.lt(minimum) | numeric.gt(maximum)]:
            rows.append(
                {
                    "row_index": index,
                    "variable": variable,
                    "value": float(numeric.loc[index]),
                    "physical_minimum": minimum,
                    "physical_maximum": maximum,
                }
            )
    return pd.DataFrame(rows, columns=["row_index", "variable", "value", "physical_minimum", "physical_maximum"])

