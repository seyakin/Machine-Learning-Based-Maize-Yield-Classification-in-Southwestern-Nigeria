#!/usr/bin/env python3
"""Tune five classifiers, evaluate the selected model, and freeze deployment files."""

from __future__ import annotations

import importlib.metadata
import json
import subprocess
from pathlib import Path

import pandas as pd
from sklearn.base import clone

from maize_yield.artifacts import save_model_bundle
from maize_yield.config import CLASS_LABELS, CLASS_TO_INT, CORE_FEATURES, load_project_config
from maize_yield.evaluation import (
    evaluate_oof_candidates,
    evaluate_selected_model,
    plot_cv_model_comparison,
)
from maize_yield.preprocessing import PHYSICAL_RANGES
from maize_yield.provenance import sha256_file, sha256_path_set
from maize_yield.splits import YieldThresholds
from maize_yield.training import tune_all_models

ROOT = Path(__file__).resolve().parents[1]


def _version(distribution: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unavailable"


def _source_code_sha256() -> str:
    paths = [
        ROOT / "app.py",
        ROOT / "pyproject.toml",
        ROOT / "requirements.txt",
        ROOT / "requirements-dev.txt",
        *sorted((ROOT / "config").glob("*.yaml")),
        *sorted((ROOT / "scripts").glob("*.py")),
        *sorted((ROOT / "src").rglob("*.py")),
    ]
    return sha256_path_set(ROOT, paths)


def main() -> None:
    config = load_project_config(ROOT / "config" / "project.yaml")
    panel = pd.read_csv(ROOT / "data" / "processed" / "southwest_maize_state_year.csv")
    external = pd.read_csv(ROOT / "data" / "processed" / "southwest_maize_external_validation.csv")
    threshold_values = json.loads((ROOT / "data" / "processed" / "yield_class_thresholds.json").read_text(encoding="utf-8"))
    thresholds = YieldThresholds(
        float(threshold_values["low_upper"]),
        float(threshold_values["moderate_upper"]),
        tuple(threshold_values.get("quantiles", (1 / 3, 2 / 3))),
    )
    metrics_dir = ROOT / "results" / "metrics"
    figure_dir = ROOT / "results" / "figures"
    models_dir = ROOT / "models"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    training = tune_all_models(
        panel,
        metrics_dir,
        random_state=config.random_seed,
        cv_folds=config.cv_folds,
        search_iterations=config.search_iterations,
    )
    plot_cv_model_comparison(training.cv_summary, figure_dir / "figure_4_9_cross_validation_model_comparison.png")
    evaluate_oof_candidates(
        panel, training.candidates, metrics_dir, config.random_seed, config.cv_folds
    )
    validation = evaluate_selected_model(
        panel,
        external,
        training.selected_pipeline,
        thresholds,
        metrics_dir,
        figure_dir,
        config.random_seed,
        config.cv_folds,
        config.bootstrap_replicates,
    )

    all_X = panel[[*CORE_FEATURES, "state"]]
    all_y = panel["yield_class"].map(CLASS_TO_INT).to_numpy(dtype=int)
    deployment = clone(training.selected_pipeline).fit(all_X, all_y)
    observed_ranges = {
        feature: {"minimum": float(panel[feature].min()), "maximum": float(panel[feature].max())}
        for feature in CORE_FEATURES
    }
    manifest_path = ROOT / "data" / "source_manifest.csv"
    metadata = {
        "schema_version": "1.0",
        "study_title": "Machine Learning Based Maize Yield Classification in Southwestern Nigeria",
        "outcome_definition": "Low, Moderate, or High maize yield class in tonnes per hectare",
        "selected_model": training.selected_row["model"],
        "feature_specification": training.selected_row["specification"],
        "feature_order": [*CORE_FEATURES, "state"],
        "numeric_features": list(CORE_FEATURES),
        "categorical_features": ["state"] if training.selected_row["specification"] == "extended" else [],
        "class_labels": list(CLASS_LABELS),
        "class_codes": CLASS_TO_INT,
        "yield_thresholds_tonnes_per_hectare": thresholds.to_dict(),
        "allowed_states": sorted(panel["state"].unique().tolist()),
        "observed_training_ranges": observed_ranges,
        "advisory_physical_ranges": {key: {"minimum": value[0], "maximum": value[1]} for key, value in PHYSICAL_RANGES.items()},
        "training_rows": int(len(panel)),
        "deployment_fit_rows": int(len(panel)),
        "training_years": [int(panel["harvest_year"].min()), int(panel["harvest_year"].max())],
        "development_rows_for_selection": int(panel["split"].eq("development").sum()),
        "independent_evaluation_fit_rows": int(panel["split"].eq("development").sum()),
        "independent_test_rows": int(panel["split"].eq("test").sum()),
        "deployment_refit_after_evaluation": True,
        "selected_cv_mean_macro_f1": float(training.selected_row["mean_macro_f1"]),
        "selected_cv_mean_roc_auc": float(training.selected_row["mean_roc_auc"]),
        "independent_test_metrics": validation["independent_test"],
        "external_validation_metrics": validation["external"],
        "source_manifest_sha256": sha256_file(manifest_path),
        "source_code_sha256": _source_code_sha256(),
        "code_commit": _commit(),
        "random_seed": config.random_seed,
        "software_versions": {
            "python": f"{__import__('sys').version_info.major}.{__import__('sys').version_info.minor}.{__import__('sys').version_info.micro}",
            "pandas": _version("pandas"),
            "numpy": _version("numpy"),
            "scikit_learn": _version("scikit-learn"),
            "xgboost": _version("xgboost"),
            "streamlit": _version("streamlit"),
        },
        "intended_use": "Research and decision support for classifying maize yield conditions in Southwestern Nigeria from the stated soil and seasonal climate inputs.",
        "limitations": [
            "The primary sample contains 150 ecological state year observations and is not a farm level causal model.",
            "Static state soil summaries do not represent within state field variation or annual soil change.",
            "Inputs are complete April to October seasonal summaries, so outputs are retrospective classifications rather than early season forecasts.",
            "The deployment artifact was refit on all 150 records after evaluation; reported independent test metrics describe the development fitted pipeline before that refit.",
            "Predictions outside observed ranges, states, or climatic regimes require caution and local validation.",
            "The application predicts a yield class, not an exact yield or agronomic prescription.",
        ],
    }
    complete_metadata = save_model_bundle(
        deployment,
        metadata,
        models_dir / "maize_yield_classifier.joblib",
        models_dir / "model_metadata.json",
    )
    (metrics_dir / "complete_validation_summary.json").write_text(
        json.dumps(validation, indent=2, default=float), encoding="utf-8"
    )
    print(json.dumps({
        "selected_model": complete_metadata["selected_model"],
        "feature_specification": complete_metadata["feature_specification"],
        "cv_macro_f1": complete_metadata["selected_cv_mean_macro_f1"],
        "test_macro_f1": complete_metadata["independent_test_metrics"]["f1_macro"],
        "test_roc_auc": complete_metadata["independent_test_metrics"]["roc_auc_macro_ovr"],
        "external_macro_f1": complete_metadata["external_validation_metrics"]["f1_macro"],
    }, indent=2))


if __name__ == "__main__":
    main()
