"""Objective aligned descriptive tables and publication quality figures."""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import CLASS_LABELS, CORE_FEATURES
from .preprocessing import missingness_table, physical_range_flags

UNITS = {
    "nitrogen": "g/kg",
    "phosphorus": "ppm",
    "potassium": "ppm",
    "temperature": "degrees Celsius",
    "humidity": "percent",
    "soil_ph": "pH units",
    "rainfall": "mm, April to October",
    "maize_yield_t_ha": "tonnes per hectare",
}
SOURCES = {
    "nitrogen": "iSDAsoil",
    "phosphorus": "iSDAsoil",
    "potassium": "iSDAsoil",
    "soil_ph": "iSDAsoil",
    "temperature": "NASA POWER",
    "humidity": "NASA POWER",
    "rainfall": "NASA POWER",
    "maize_yield_t_ha": "GROW Africa HarvestStat",
}


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _descriptive(frame: pd.DataFrame) -> pd.DataFrame:
    variables = ["maize_yield_t_ha", *CORE_FEATURES]
    result = frame[variables].describe(percentiles=[0.25, 0.5, 0.75]).T.reset_index()
    result = result.rename(
        columns={
            "index": "variable",
            "count": "n",
            "25%": "q1",
            "50%": "median",
            "75%": "q3",
        }
    )
    result["iqr"] = result["q3"] - result["q1"]
    result.insert(1, "unit", result["variable"].map(UNITS))
    return result[["variable", "unit", "n", "mean", "std", "min", "q1", "median", "q3", "iqr", "max"]]


def _standardised_difference(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    development = frame[frame["split"].eq("development")]
    test = frame[frame["split"].eq("test")]
    for variable in CORE_FEATURES:
        mean_dev, mean_test = development[variable].mean(), test[variable].mean()
        pooled = np.sqrt((development[variable].var(ddof=1) + test[variable].var(ddof=1)) / 2)
        smd = (mean_test - mean_dev) / pooled if pooled else 0.0
        rows.append(
            {
                "variable": variable,
                "development_mean": mean_dev,
                "test_mean": mean_test,
                "standardised_mean_difference": smd,
            }
        )
    return pd.DataFrame(rows)


def generate_eda(
    frame: pd.DataFrame,
    table_dir: Path | str,
    figure_dir: Path | str,
    boundaries_path: Path | str | None = None,
    external_path: Path | str | None = None,
    thresholds_path: Path | str | None = None,
) -> tuple[list[Path], list[Path]]:
    table_dir, figure_dir = Path(table_dir), Path(figure_dir)
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    palette = {"Low": "#D55E00", "Moderate": "#E69F00", "High": "#0072B2"}
    tables: dict[str, pd.DataFrame] = {}
    tables["table_4_1_sample_flow.csv"] = pd.DataFrame(
        [
            ["Eligible GROW Africa state year maize observations", 150],
            ["Rows excluded after outcome and key validation", 0],
            ["Complete analytical panel", len(frame)],
            ["Development observations", int(frame["split"].eq("development").sum())],
            ["Independent test observations", int(frame["split"].eq("test").sum())],
        ],
        columns=["stage", "observations"],
    )
    tables["table_4_2_missingness.csv"] = missingness_table(frame)
    tables["table_4_3_descriptive_statistics.csv"] = _descriptive(frame)
    tables["table_4_4_class_distribution.csv"] = (
        frame.groupby(["split", "yield_class"], observed=False)
        .size()
        .rename("n")
        .reset_index()
        .assign(percent=lambda x: x["n"] / x.groupby("split")["n"].transform("sum") * 100)
    )
    variables = ["maize_yield_t_ha", *CORE_FEATURES]
    tables["table_4_5_spearman_correlations.csv"] = frame[variables].corr(method="spearman").reset_index(names="variable")
    tables["table_4_6_state_summary.csv"] = (
        frame.groupby("state", as_index=False)
        .agg(
            n=("maize_yield_t_ha", "size"),
            mean_yield=("maize_yield_t_ha", "mean"),
            sd_yield=("maize_yield_t_ha", "std"),
            min_yield=("maize_yield_t_ha", "min"),
            max_yield=("maize_yield_t_ha", "max"),
            mean_temperature=("temperature", "mean"),
            mean_humidity=("humidity", "mean"),
            mean_rainfall=("rainfall", "mean"),
        )
    )
    tables["table_4_7_feature_dictionary.csv"] = pd.DataFrame(
        [
            {
                "variable": variable,
                "role": "outcome" if variable == "maize_yield_t_ha" else "predictor",
                "unit": UNITS[variable],
                "source": SOURCES[variable],
                "transformation": "none after source harmonisation",
            }
            for variable in variables
        ]
        + [
            {"variable": "state", "role": "extended model categorical predictor", "unit": "category", "source": "GROW Africa and geoBoundaries", "transformation": "one hot encoding inside each fold"},
            {"variable": "harvest_year", "role": "grouping and partition only", "unit": "year", "source": "GROW Africa", "transformation": "excluded from model predictors"},
        ]
    )
    tables["table_4_8_development_test_balance.csv"] = _standardised_difference(frame)
    tables["table_4_9_physical_range_flags.csv"] = physical_range_flags(frame)
    if thresholds_path and Path(thresholds_path).exists():
        values = json.loads(Path(thresholds_path).read_text(encoding="utf-8"))
        tables["table_4_10_yield_thresholds.csv"] = pd.DataFrame(
            [
                ["Low", f"yield <= {values['low_upper']:.6f}"],
                ["Moderate", f"{values['low_upper']:.6f} < yield <= {values['moderate_upper']:.6f}"],
                ["High", f"yield > {values['moderate_upper']:.6f}"],
            ],
            columns=["yield_class", "development_derived_rule_t_ha"],
        )
    table_paths = []
    for name, table in tables.items():
        destination = table_dir / name
        table.to_csv(destination, index=False)
        table_paths.append(destination)

    figure_paths: list[Path] = []

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    sns.histplot(frame, x="maize_yield_t_ha", hue="yield_class", hue_order=CLASS_LABELS, palette=palette, bins=18, element="step", stat="count", common_norm=False, ax=ax)
    ax.set(xlabel="Maize yield (tonnes per hectare)", ylabel="State year observations", title="Distribution of maize yield and development derived classes")
    path = figure_dir / "figure_4_1_yield_distribution.png"; _save(fig, path); figure_paths.append(path)

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    missing = missingness_table(frame).sort_values("missing_percent", ascending=True)
    ax.barh(missing["variable"], missing["missing_percent"], color="#0072B2")
    ax.set(xlabel="Missing values (%)", ylabel="", title="Missingness in the analytical dataset", xlim=(0, max(1, missing["missing_percent"].max() * 1.1)))
    path = figure_dir / "figure_4_2_missingness.png"; _save(fig, path); figure_paths.append(path)

    fig, ax = plt.subplots(figsize=(7.8, 6.2))
    correlation = frame[variables].corr(method="spearman")
    sns.heatmap(correlation, annot=True, fmt=".2f", cmap="vlag", center=0, vmin=-1, vmax=1, square=True, linewidths=.4, ax=ax)
    ax.set_title("Spearman correlations among yield, soil, and climate variables")
    path = figure_dir / "figure_4_3_correlation_heatmap.png"; _save(fig, path); figure_paths.append(path)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    sns.boxplot(data=frame, x="state", y="maize_yield_t_ha", hue="state", palette="colorblind", legend=False, ax=ax)
    ax.set(xlabel="State", ylabel="Maize yield (tonnes per hectare)", title="Maize yield variation across Southwestern Nigerian states")
    path = figure_dir / "figure_4_4_yield_by_state.png"; _save(fig, path); figure_paths.append(path)

    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    sns.lineplot(data=frame, x="harvest_year", y="maize_yield_t_ha", hue="state", marker="o", markersize=3.5, linewidth=1.2, palette="colorblind", ax=ax)
    for year in sorted(frame.loc[frame["split"].eq("test"), "harvest_year"].unique()):
        ax.axvline(year, color="0.7", linewidth=.6, linestyle=":")
    ax.set(xlabel="Harvest year", ylabel="Maize yield (tonnes per hectare)", title="Annual maize yield by state; dotted lines mark independent test years")
    ax.legend(title="State", ncol=3, frameon=True)
    path = figure_dir / "figure_4_5_yield_trends.png"; _save(fig, path); figure_paths.append(path)

    long = frame.melt(id_vars=["yield_class"], value_vars=list(CORE_FEATURES), var_name="feature", value_name="value")
    long["standardised_value"] = long.groupby("feature")["value"].transform(lambda x: (x - x.mean()) / x.std(ddof=0))
    fig, ax = plt.subplots(figsize=(10.0, 5.3))
    sns.boxplot(data=long, x="feature", y="standardised_value", hue="yield_class", hue_order=CLASS_LABELS, palette=palette, showfliers=False, ax=ax)
    ax.axhline(0, color="0.4", linewidth=.7)
    ax.set(xlabel="Predictor", ylabel="Standardised value", title="Soil and climate features across maize yield classes")
    ax.tick_params(axis="x", rotation=28); ax.legend(title="Yield class", ncol=3)
    path = figure_dir / "figure_4_6_features_by_class.png"; _save(fig, path); figure_paths.append(path)

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0))
    sns.countplot(data=frame, x="yield_class", hue="split", order=CLASS_LABELS, palette=["#56B4E9", "#CC79A7"], ax=axes[0])
    axes[0].set(xlabel="Yield class", ylabel="Observations", title="Class support by partition")
    balance = _standardised_difference(frame)
    sns.barplot(data=balance, y="variable", x="standardised_mean_difference", color="#009E73", ax=axes[1])
    axes[1].axvline(0, color="0.3", linewidth=.7); axes[1].axvline(-.1, color="0.7", linestyle=":"); axes[1].axvline(.1, color="0.7", linestyle=":")
    axes[1].set(xlabel="Test minus development standardised mean", ylabel="", title="Feature balance")
    fig.tight_layout()
    path = figure_dir / "figure_4_7_partition_diagnostics.png"; _save(fig, path); figure_paths.append(path)

    if boundaries_path:
        boundaries = gpd.read_file(boundaries_path)
        southwest = boundaries[boundaries["shapeName"].isin(frame["state"].unique())]
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        southwest.plot(column="shapeName", cmap="Pastel1", edgecolor="0.25", linewidth=.7, ax=ax)
        for _, row in southwest.iterrows():
            point = row.geometry.representative_point()
            ax.text(point.x, point.y, row.shapeName, ha="center", va="center", fontsize=8)
        if external_path and Path(external_path).exists():
            external = pd.read_csv(external_path)
            ax.scatter(external["longitude"], external["latitude"], s=8, c="#D55E00", alpha=.35, label="External records")
            ax.legend(loc="lower left", frameon=True)
        ax.set(title="Study area and geographically local external observations", xlabel="Longitude", ylabel="Latitude")
        path = figure_dir / "figure_4_8_study_area.png"; _save(fig, path); figure_paths.append(path)

    manifest = pd.DataFrame(
        [{"figure": path.name, "dpi": 300, "format": "PNG"} for path in figure_paths]
    )
    manifest.to_csv(table_dir / "figure_manifest.csv", index=False)
    return table_paths, figure_paths

