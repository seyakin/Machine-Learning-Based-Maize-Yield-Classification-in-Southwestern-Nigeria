"""Validated project configuration and fixed research constants."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

CORE_FEATURES = (
    "nitrogen",
    "phosphorus",
    "potassium",
    "temperature",
    "humidity",
    "soil_ph",
    "rainfall",
)
SOIL_FEATURES = ("nitrogen", "phosphorus", "potassium", "soil_ph")
CLIMATE_FEATURES = ("temperature", "humidity", "rainfall")
SOUTHWEST_STATES = ("Ekiti", "Lagos", "Ogun", "Ondo", "Osun", "Oyo")
CLASS_LABELS = ("Low", "Moderate", "High")
CLASS_TO_INT = {label: index for index, label in enumerate(CLASS_LABELS)}
INT_TO_CLASS = {index: label for label, index in CLASS_TO_INT.items()}
RANDOM_SEED = 20260827


@dataclass(frozen=True)
class ProjectConfig:
    random_seed: int
    primary_test_years: tuple[int, ...]
    cv_folds: int
    growing_season_months: tuple[int, ...]
    sensitivity_season_months: tuple[int, ...]
    output_root: Path
    primary_start_year: int = 1999
    primary_end_year: int = 2023
    temporal_training_end_year: int = 2019
    temporal_test_start_year: int = 2020
    bootstrap_replicates: int = 2000
    search_iterations: int = 15


def _int_tuple(data: dict[str, Any], key: str) -> tuple[int, ...]:
    value = data.get(key)
    if not isinstance(value, list) or not value or any(
        isinstance(item, bool) or not isinstance(item, int) for item in value
    ):
        raise ValueError(f"{key} must be a nonempty list of integers")
    if len(value) != len(set(value)):
        raise ValueError(f"{key} values must be unique")
    return tuple(value)


def load_project_config(path: Path | str = Path("config/project.yaml")) -> ProjectConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError("project configuration must be a mapping")
    years = _int_tuple(raw, "primary_test_years")
    growing = _int_tuple(raw, "growing_season_months")
    sensitivity = _int_tuple(raw, "sensitivity_season_months")
    if any(month not in range(1, 13) for month in growing + sensitivity):
        raise ValueError("season months must be between 1 and 12")
    folds = raw.get("cv_folds")
    seed = raw.get("random_seed")
    if isinstance(folds, bool) or not isinstance(folds, int) or folds < 3:
        raise ValueError("cv_folds must be an integer of at least 3")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("random_seed must be an integer")
    return ProjectConfig(
        random_seed=seed,
        primary_test_years=years,
        cv_folds=folds,
        growing_season_months=growing,
        sensitivity_season_months=sensitivity,
        output_root=Path(str(raw.get("output_root", "results"))),
        primary_start_year=int(raw.get("primary_start_year", 1999)),
        primary_end_year=int(raw.get("primary_end_year", 2023)),
        temporal_training_end_year=int(raw.get("temporal_training_end_year", 2019)),
        temporal_test_start_year=int(raw.get("temporal_test_start_year", 2020)),
        bootstrap_replicates=int(raw.get("bootstrap_replicates", 2000)),
        search_iterations=int(raw.get("search_iterations", 15)),
    )

