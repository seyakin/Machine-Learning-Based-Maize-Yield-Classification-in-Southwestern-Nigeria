"""iSDAsoil polygon summaries and NASA POWER seasonal aggregation."""

from __future__ import annotations

import calendar
import json
import os
import warnings
from pathlib import Path
from typing import Iterable, Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds
from shapely.geometry import Point

from .config import SOUTHWEST_STATES

ISDA_URLS = {
    "nitrogen": "https://isdasoil.s3.amazonaws.com/soil_data/nitrogen_total/nitrogen_total.tif",
    "phosphorus": "https://isdasoil.s3.amazonaws.com/soil_data/phosphorous_extractable/phosphorous_extractable.tif",
    "potassium": "https://isdasoil.s3.amazonaws.com/soil_data/potassium_extractable/potassium_extractable.tif",
    "soil_ph": "https://isdasoil.s3.amazonaws.com/soil_data/ph/ph.tif",
}


def inverse_isda_transform(values: np.ndarray, property_name: str) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if property_name == "nitrogen":
        return np.expm1(values / 100.0)
    if property_name in {"phosphorus", "potassium"}:
        return np.expm1(values / 10.0)
    if property_name == "soil_ph":
        return values / 10.0
    raise ValueError(f"unsupported iSDAsoil property: {property_name}")


def extract_isda_state_summaries(
    boundaries_path: Path | str,
    overview_factor: int = 32,
) -> pd.DataFrame:
    """Calculate robust topsoil summaries from COG overviews within each state."""

    os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
    os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")
    os.environ.setdefault("GDAL_HTTP_UNSAFESSL", "YES")
    states = gpd.read_file(boundaries_path)
    states = states[states["shapeName"].isin(SOUTHWEST_STATES)][
        ["shapeName", "geometry"]
    ].rename(columns={"shapeName": "state"})
    states = states.to_crs("EPSG:3857")
    rows: list[dict[str, float | int | str]] = []
    for property_name, url in ISDA_URLS.items():
        with rasterio.open(url) as source:
            for _, row in states.iterrows():
                window = from_bounds(*row.geometry.bounds, transform=source.transform)
                window = window.round_offsets().round_lengths()
                out_width = max(1, int(np.ceil(window.width / overview_factor)))
                out_height = max(1, int(np.ceil(window.height / overview_factor)))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    array = source.read(
                        1,
                        window=window,
                        out_shape=(out_height, out_width),
                        masked=True,
                        resampling=Resampling.nearest,
                    )
                transform = source.window_transform(window) * Affine.scale(
                    window.width / out_width, window.height / out_height
                )
                inside = geometry_mask(
                    [row.geometry.__geo_interface__],
                    out_shape=(out_height, out_width),
                    transform=transform,
                    invert=True,
                )
                valid = inside & ~np.ma.getmaskarray(array)
                encoded = np.asarray(array.data)[valid]
                encoded = encoded[(encoded >= 0) & (encoded < 255)]
                values = inverse_isda_transform(encoded, property_name)
                rows.append(
                    {
                        "state": row.state,
                        "property": property_name,
                        "median": float(np.median(values)),
                        "q1": float(np.quantile(values, 0.25)),
                        "q3": float(np.quantile(values, 0.75)),
                        "valid_overview_pixels": int(values.size),
                        "overview_factor": overview_factor,
                    }
                )
    long = pd.DataFrame(rows)
    medians = long.pivot(index="state", columns="property", values="median").reset_index()
    medians.columns.name = None
    quality = long.pivot(index="state", columns="property", values="valid_overview_pixels")
    quality = quality.add_suffix("_valid_pixels").reset_index()
    result = medians.merge(quality, on="state", how="left")
    result.attrs["long_summary"] = long
    return result.sort_values("state").reset_index(drop=True)


def _power_parameter_frame(path: Path | str, parameter: str) -> pd.DataFrame:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    rows: list[dict[str, float | int]] = []
    for feature in data["features"]:
        longitude, latitude, *_ = feature["geometry"]["coordinates"]
        values = feature["properties"]["parameter"][parameter]
        for key, value in values.items():
            if len(key) != 6:
                continue
            rows.append(
                {
                    "longitude": float(longitude),
                    "latitude": float(latitude),
                    "year": int(key[:4]),
                    "month": int(key[4:]),
                    parameter: np.nan if float(value) <= -900 else float(value),
                }
            )
    return pd.DataFrame(rows)


def aggregate_power_months(frame: pd.DataFrame, months: Sequence[int]) -> pd.DataFrame:
    selected = frame[frame["month"].isin(months)].copy()
    aggregation: dict[str, tuple[str, str]] = {
        "T2M": ("T2M", "mean"),
        "RH2M": ("RH2M", "mean"),
        "PRECTOTCORR": ("PRECTOTCORR", "mean"),
    }
    if "grid_id" in selected:
        aggregation["power_grid_cells"] = ("grid_id", "nunique")
    selected = selected.groupby(["state", "year", "month"], as_index=False).agg(**aggregation)
    if "power_grid_cells" not in selected:
        selected["power_grid_cells"] = 1
    if "days_in_month" not in selected:
        selected["days_in_month"] = [
            calendar.monthrange(int(year), int(month))[1]
            for year, month in zip(selected["year"], selected["month"])
        ]
    selected["rainfall_month_mm"] = selected["PRECTOTCORR"] * selected["days_in_month"]
    result = (
        selected.groupby(["state", "year"], as_index=False)
        .agg(
            temperature=("T2M", "mean"),
            humidity=("RH2M", "mean"),
            rainfall=("rainfall_month_mm", "sum"),
            power_grid_cells=("power_grid_cells", "max"),
        )
        .rename(columns={"year": "harvest_year"})
    )
    return result


def extract_power_state_features(
    parameter_paths: dict[str, Path | str],
    boundaries_path: Path | str,
    months: Sequence[int],
) -> pd.DataFrame:
    frames = [_power_parameter_frame(parameter_paths[name], name) for name in ("T2M", "RH2M", "PRECTOTCORR")]
    combined = frames[0]
    for frame in frames[1:]:
        combined = combined.merge(frame, on=["longitude", "latitude", "year", "month"], how="outer")
    coordinates = combined[["longitude", "latitude"]].drop_duplicates().reset_index(drop=True)
    coordinates["grid_id"] = [f"POWER{index + 1:03d}" for index in range(len(coordinates))]
    boundaries = gpd.read_file(boundaries_path)
    boundaries = boundaries[boundaries["shapeName"].isin(SOUTHWEST_STATES)][["shapeName", "geometry"]]
    assignments: list[dict[str, str | float]] = []
    for _, state in boundaries.iterrows():
        selected = coordinates[
            coordinates.apply(
                lambda row: state.geometry.covers(Point(row.longitude, row.latitude)), axis=1
            )
        ]
        if selected.empty:
            centroid = state.geometry.representative_point()
            distance = coordinates.apply(
                lambda row: Point(row.longitude, row.latitude).distance(centroid), axis=1
            )
            selected = coordinates.loc[[distance.idxmin()]]
        for _, grid in selected.iterrows():
            assignments.append(
                {
                    "state": state.shapeName,
                    "longitude": grid.longitude,
                    "latitude": grid.latitude,
                    "grid_id": grid.grid_id,
                }
            )
    assignment_frame = pd.DataFrame(assignments)
    state_months = assignment_frame.merge(combined, on=["longitude", "latitude"], how="left")
    state_months = (
        state_months.groupby(["state", "grid_id", "year", "month"], as_index=False)[
            ["T2M", "RH2M", "PRECTOTCORR"]
        ].mean()
    )
    return aggregate_power_months(state_months, months)
