"""Normalisation of GROW Africa regional and georeferenced maize records."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from .config import SOUTHWEST_STATES


def load_primary_panel(path: Path | str) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name="Sheet1")
    mask = (
        raw["country"].eq("Nigeria")
        & raw["admin_1"].isin(SOUTHWEST_STATES)
        & raw["crop"].astype(str).str.casefold().eq("maize")
        & raw["harvest_year"].between(1999, 2023)
    )
    panel = raw.loc[
        mask,
        ["admin_1", "harvest_year", "yieldTonHa", "Source", "QC_flag_Y", "L1_GID"],
    ].rename(
        columns={
            "admin_1": "state",
            "yieldTonHa": "maize_yield_t_ha",
            "Source": "yield_source",
            "QC_flag_Y": "yield_quality_flag",
            "L1_GID": "grow_l1_gid",
        }
    )
    panel["harvest_year"] = panel["harvest_year"].astype(int)
    panel["maize_yield_t_ha"] = pd.to_numeric(panel["maize_yield_t_ha"], errors="coerce")
    panel = panel.dropna(subset=["maize_yield_t_ha"])
    panel = panel[panel["maize_yield_t_ha"].gt(0)].sort_values(
        ["state", "harvest_year"]
    )
    if panel.duplicated(["state", "harvest_year"]).any():
        raise ValueError("duplicate state year observations in primary panel")
    expected = pd.MultiIndex.from_product(
        [SOUTHWEST_STATES, range(1999, 2024)], names=["state", "harvest_year"]
    )
    actual = pd.MultiIndex.from_frame(panel[["state", "harvest_year"]])
    missing = expected.difference(actual)
    if len(panel) != 150 or len(missing):
        raise ValueError(f"primary panel is incomplete; {len(panel)} rows and {len(missing)} missing keys")
    return panel.reset_index(drop=True)


def _assign_states(records: pd.DataFrame, boundaries_path: Path | str) -> pd.DataFrame:
    boundaries = gpd.read_file(boundaries_path)
    boundaries = boundaries[boundaries["shapeName"].isin(SOUTHWEST_STATES)][
        ["shapeName", "geometry"]
    ].rename(columns={"shapeName": "state"})
    points = gpd.GeoDataFrame(
        records.copy(),
        geometry=gpd.points_from_xy(records["longitude"], records["latitude"]),
        crs="EPSG:4326",
    )
    joined = gpd.sjoin(points, boundaries, how="inner", predicate="within")
    return pd.DataFrame(joined.drop(columns=["geometry", "index_right"]))


def load_external_records(raw_dir: Path | str, boundaries_path: Path | str) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    frames: list[pd.DataFrame] = []

    point = pd.read_excel(raw_dir / "GROW-Africa_Point.xlsx")
    point = point[
        point["Country"].eq("Nigeria")
        & point["Crop"].astype(str).str.casefold().eq("maize")
    ].rename(
        columns={
            "HarvestYear": "harvest_year",
            "Latitude": "latitude",
            "Longitude": "longitude",
            "Yield_ton_ha_": "maize_yield_t_ha",
            "Source": "source_detail",
        }
    )
    point["measurement_method"] = "Georeferenced field study"
    frames.append(point[["harvest_year", "latitude", "longitude", "maize_yield_t_ha", "source_detail", "measurement_method"]])

    cropcut = pd.read_excel(raw_dir / "GROW-Africa_LSMS_cropcut.xlsx")
    cropcut = cropcut[
        cropcut["Country"].eq("Nigeria")
        & cropcut["Crop"].astype(str).str.casefold().eq("maize")
    ].rename(
        columns={
            "Year": "harvest_year",
            "GPS_lat": "latitude",
            "GPS_lon": "longitude",
            "Yield_ton_ha_": "maize_yield_t_ha",
            "Source": "source_detail",
        }
    )
    cropcut["measurement_method"] = "LSMS crop cut"
    frames.append(cropcut[["harvest_year", "latitude", "longitude", "maize_yield_t_ha", "source_detail", "measurement_method"]])

    survey = pd.read_excel(raw_dir / "GROW-Africa_LSMS_survey.xlsx")
    survey = survey[
        survey["Country"].eq("Nigeria")
        & survey["Crop"].astype(str).str.casefold().eq("maize")
    ].copy()
    survey["maize_yield_t_ha"] = survey[
        ["YieldUsingGPS_ton_ha_", "Yield_ton_ha_", "YieldEst2UsingGPS_ton_ha_", "YieldEst2_ton_ha_"]
    ].bfill(axis=1).iloc[:, 0]
    survey = survey.rename(
        columns={
            "AgYearEnd": "harvest_year",
            "GPS_lat": "latitude",
            "GPS_lon": "longitude",
            "Source": "source_detail",
        }
    )
    survey["measurement_method"] = "LSMS household survey"
    frames.append(survey[["harvest_year", "latitude", "longitude", "maize_yield_t_ha", "source_detail", "measurement_method"]])

    records = pd.concat(frames, ignore_index=True)
    for column in ["harvest_year", "latitude", "longitude", "maize_yield_t_ha"]:
        records[column] = pd.to_numeric(records[column], errors="coerce")
    records = records.dropna(subset=["harvest_year", "latitude", "longitude", "maize_yield_t_ha"])
    records = records[
        records["harvest_year"].between(1999, 2023)
        & records["maize_yield_t_ha"].gt(0)
        & records["maize_yield_t_ha"].le(20)
    ]
    records["harvest_year"] = records["harvest_year"].astype(int)
    records = _assign_states(records, boundaries_path)
    records = records.reset_index(drop=True)
    records.insert(0, "external_id", [f"EXT{index + 1:05d}" for index in range(len(records))])
    return records

