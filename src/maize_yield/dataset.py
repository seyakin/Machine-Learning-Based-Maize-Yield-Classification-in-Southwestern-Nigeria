"""Construction and validation of the state harvest year analytical panel."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import CORE_FEATURES, SOUTHWEST_STATES
from .splits import YieldThresholds, make_primary_partition


def build_analytical_panel(
    yield_panel: pd.DataFrame,
    soil_features: pd.DataFrame,
    climate_features: pd.DataFrame,
    test_years: tuple[int, ...],
) -> tuple[pd.DataFrame, YieldThresholds]:
    panel = yield_panel.merge(soil_features, on="state", how="left", validate="many_to_one")
    panel = panel.merge(
        climate_features,
        on=["state", "harvest_year"],
        how="left",
        validate="one_to_one",
    )
    required = ["state", "harvest_year", "maize_yield_t_ha", *CORE_FEATURES]
    if panel[required].isna().any().any():
        missing = panel.loc[panel[required].isna().any(axis=1), ["state", "harvest_year"]]
        raise ValueError(f"analytical panel has missing required values: {missing.to_dict('records')[:5]}")
    if len(panel) != 150 or set(panel["state"]) != set(SOUTHWEST_STATES):
        raise ValueError("analytical panel must contain 150 rows across the six Southwest states")
    panel, thresholds = make_primary_partition(panel, test_years)
    ordered = [
        "state",
        "harvest_year",
        "maize_yield_t_ha",
        *CORE_FEATURES,
        "grow_l1_gid",
        "yield_source",
        "yield_quality_flag",
        "power_grid_cells",
        "split",
        "yield_class",
    ]
    return panel[ordered].sort_values(["state", "harvest_year"]).reset_index(drop=True), thresholds


def save_panel(panel: pd.DataFrame, path: Path | str) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(destination, index=False)

