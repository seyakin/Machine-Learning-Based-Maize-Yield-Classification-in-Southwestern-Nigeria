#!/usr/bin/env python3
"""Build the public state year panel and geographically local external set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from maize_yield.config import load_project_config
from maize_yield.dataset import build_analytical_panel, save_panel
from maize_yield.grow_africa import load_external_records, load_primary_panel
from maize_yield.provenance import load_source_records, write_source_manifest
from maize_yield.spatial_features import extract_isda_state_summaries, extract_power_state_features

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"


def build(refresh_soil: bool = False) -> pd.DataFrame:
    config = load_project_config(ROOT / "config" / "project.yaml")
    INTERIM.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    boundaries = RAW / "geoBoundaries-NGA-ADM1.geojson"
    grow_dir = RAW / "GROW-Africa-Database"

    soil_path = INTERIM / "isdasoil_state_summary.csv"
    soil_long_path = INTERIM / "isdasoil_state_summary_long.csv"
    if refresh_soil or not soil_path.exists():
        soil = extract_isda_state_summaries(boundaries)
        long_summary = soil.attrs.get("long_summary")
        soil.to_csv(soil_path, index=False)
        if isinstance(long_summary, pd.DataFrame):
            long_summary.to_csv(soil_long_path, index=False)
    else:
        soil = pd.read_csv(soil_path)

    power_paths = {
        "T2M": RAW / "nasa_power_T2M.json",
        "RH2M": RAW / "nasa_power_RH2M.json",
        "PRECTOTCORR": RAW / "nasa_power_PRECTOTCORR.json",
    }
    climate = extract_power_state_features(power_paths, boundaries, config.growing_season_months)
    climate.to_csv(INTERIM / "nasa_power_state_year_april_october.csv", index=False)
    climate_sensitivity = extract_power_state_features(
        power_paths, boundaries, config.sensitivity_season_months
    )
    climate_sensitivity.to_csv(INTERIM / "nasa_power_state_year_march_november.csv", index=False)

    yields = load_primary_panel(grow_dir / "GROW-Africa_Regional.xlsx")
    yields.to_csv(INTERIM / "grow_africa_primary_yield.csv", index=False)
    panel, thresholds = build_analytical_panel(yields, soil, climate, config.primary_test_years)
    save_panel(panel, PROCESSED / "southwest_maize_state_year.csv")
    with (PROCESSED / "yield_class_thresholds.json").open("w", encoding="utf-8") as handle:
        json.dump(thresholds.to_dict(), handle, indent=2)

    external = load_external_records(grow_dir, boundaries)
    external = external.merge(
        soil[["state", "nitrogen", "phosphorus", "potassium", "soil_ph"]],
        on="state",
        how="left",
        validate="many_to_one",
    ).merge(climate, on=["state", "harvest_year"], how="inner", validate="many_to_one")
    external.to_csv(PROCESSED / "southwest_maize_external_validation.csv", index=False)

    local_paths = {
        "grow_africa": RAW / "GROW-Africa-Database.zip",
        "geoboundaries": boundaries,
        "nasa_power": RAW / "nasa_power_T2M.json",
    }
    write_source_manifest(
        load_source_records(ROOT / "config" / "sources.yaml"),
        ROOT / "data" / "source_manifest.csv",
        local_paths,
    )
    print(f"Primary analytical panel: {len(panel)} rows")
    print(f"Development rows: {(panel['split'] == 'development').sum()}")
    print(f"Independent test rows: {(panel['split'] == 'test').sum()}")
    print(f"External validation rows: {len(external)}")
    print(f"Thresholds: {thresholds.to_dict()}")
    return panel


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-soil", action="store_true")
    args = parser.parse_args()
    build(refresh_soil=args.refresh_soil)

