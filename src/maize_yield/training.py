"""Grouped model tuning, fold evidence, and prespecified model selection."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import RandomizedSearchCV, cross_validate
from sklearn.pipeline import Pipeline

from .config import CLASS_TO_INT, CORE_FEATURES
from .models import ModelSpec, model_registry
from .preprocessing import build_preprocessor
from .splits import make_grouped_cv


@dataclass
class TrainingResult:
    candidates: dict[tuple[str, str], Pipeline]
    cv_summary: pd.DataFrame
    cv_folds: pd.DataFrame
    hyperparameters: pd.DataFrame
    selected_row: dict[str, Any]
    selected_pipeline: Pipeline


def select_best_model(summary: pd.DataFrame, folds: int) -> dict[str, Any]:
    if summary.empty:
        raise ValueError("model summary is empty")
    best_index = summary["mean_macro_f1"].idxmax()
    best = summary.loc[best_index]
    standard_error = float(best["std_macro_f1"]) / math.sqrt(folds)
    eligible = summary[summary["mean_macro_f1"].ge(float(best["mean_macro_f1"]) - standard_error)].copy()
    eligible = eligible.sort_values(
        ["mean_roc_auc", "std_macro_f1", "complexity_rank", "mean_macro_f1"],
        ascending=[False, True, True, False],
    )
    selected = eligible.iloc[0].to_dict()
    selected["one_standard_error_threshold"] = float(best["mean_macro_f1"] - standard_error)
    selected["eligible_models"] = int(len(eligible))
    return selected


def _pipeline(spec: ModelSpec, specification: str) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", build_preprocessor(specification, spec.scale_numeric)),
            ("model", clone(spec.estimator)),
        ]
    )


def _json_parameters(parameters: dict[str, Any]) -> str:
    clean = {key.replace("model__", ""): value for key, value in parameters.items()}
    return json.dumps(clean, sort_keys=True, default=str)


def _fold_assignments(frame: pd.DataFrame, y: np.ndarray, groups: np.ndarray, folds: int, seed: int) -> pd.DataFrame:
    cv = make_grouped_cv(folds, seed)
    rows = []
    X = frame[[*CORE_FEATURES, "state"]]
    for fold, (training, validation) in enumerate(cv.split(X, y, groups), start=1):
        for index in validation:
            rows.append(
                {
                    "fold": fold,
                    "row_index": int(frame.index[index]),
                    "state": frame.iloc[index]["state"],
                    "harvest_year": int(groups[index]),
                    "yield_class": int(y[index]),
                    "partition": "validation",
                }
            )
    return pd.DataFrame(rows).sort_values(["fold", "harvest_year", "state"])


def tune_all_models(
    panel: pd.DataFrame,
    output_dir: Path | str,
    random_state: int,
    cv_folds: int = 5,
    search_iterations: int = 15,
) -> TrainingResult:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    development = panel[panel["split"].eq("development")].reset_index(drop=True)
    X = development[[*CORE_FEATURES, "state"]]
    y = development["yield_class"].map(CLASS_TO_INT).to_numpy(dtype=int)
    groups = development["harvest_year"].to_numpy()
    cv = make_grouped_cv(cv_folds, random_state)
    scorer = make_scorer(f1_score, average="macro", zero_division=0)
    registry = model_registry(random_state)
    candidates: dict[tuple[str, str], Pipeline] = {}
    summary_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    parameter_rows: list[dict[str, Any]] = []

    for specification in ("core", "extended"):
        for name, spec in registry.items():
            search = RandomizedSearchCV(
                estimator=_pipeline(spec, specification),
                param_distributions=spec.search_space,
                n_iter=search_iterations,
                scoring={"macro_f1": scorer, "roc_auc": "roc_auc_ovr"},
                refit="macro_f1",
                cv=cv,
                n_jobs=-1,
                random_state=random_state,
                return_train_score=False,
                error_score="raise",
            )
            search.fit(X, y, groups=groups)
            best = search.best_estimator_
            candidates[(name, specification)] = best
            best_index = search.best_index_
            f1_values = np.array(
                [search.cv_results_[f"split{fold}_test_macro_f1"][best_index] for fold in range(cv_folds)],
                dtype=float,
            )
            auc_values = np.array(
                [search.cv_results_[f"split{fold}_test_roc_auc"][best_index] for fold in range(cv_folds)],
                dtype=float,
            )
            for fold in range(cv_folds):
                fold_rows.append(
                    {
                        "model": name,
                        "specification": specification,
                        "fold": fold + 1,
                        "macro_f1": f1_values[fold],
                        "roc_auc_ovr": auc_values[fold],
                    }
                )
            summary_rows.append(
                {
                    "model": name,
                    "specification": specification,
                    "mean_macro_f1": float(f1_values.mean()),
                    "std_macro_f1": float(f1_values.std(ddof=1)),
                    "mean_roc_auc": float(auc_values.mean()),
                    "std_roc_auc": float(auc_values.std(ddof=1)),
                    "complexity_rank": spec.complexity_rank,
                    "search_candidates": int(search_iterations),
                }
            )
            parameter_rows.append(
                {
                    "model": name,
                    "specification": specification,
                    "best_parameters": _json_parameters(search.best_params_),
                    "best_search_macro_f1": float(search.best_score_),
                }
            )

    dummy = Pipeline(
        [
            ("preprocess", build_preprocessor("core", False)),
            ("model", DummyClassifier(strategy="prior", random_state=random_state)),
        ]
    )
    dummy_scores = cross_validate(
        dummy,
        X,
        y,
        groups=groups,
        cv=cv,
        scoring={"macro_f1": scorer, "roc_auc": "roc_auc_ovr"},
        n_jobs=-1,
    )
    for fold, (f1_value, auc_value) in enumerate(zip(dummy_scores["test_macro_f1"], dummy_scores["test_roc_auc"]), start=1):
        fold_rows.append({"model": "Dummy prior baseline", "specification": "core", "fold": fold, "macro_f1": f1_value, "roc_auc_ovr": auc_value})
    summary_rows.append(
        {
            "model": "Dummy prior baseline",
            "specification": "core",
            "mean_macro_f1": float(dummy_scores["test_macro_f1"].mean()),
            "std_macro_f1": float(dummy_scores["test_macro_f1"].std(ddof=1)),
            "mean_roc_auc": float(dummy_scores["test_roc_auc"].mean()),
            "std_roc_auc": float(dummy_scores["test_roc_auc"].std(ddof=1)),
            "complexity_rank": 0,
            "search_candidates": 0,
        }
    )

    summary = pd.DataFrame(summary_rows)
    requested_summary = summary[~summary["model"].eq("Dummy prior baseline")]
    selected = select_best_model(requested_summary, cv_folds)
    selected_key = (str(selected["model"]), str(selected["specification"]))
    selected_pipeline = candidates[selected_key]
    selected_pipeline.fit(X, y)
    folds_frame = pd.DataFrame(fold_rows)
    parameters = pd.DataFrame(parameter_rows)
    assignments = _fold_assignments(development, y, groups, cv_folds, random_state)

    summary.sort_values(["mean_macro_f1", "mean_roc_auc"], ascending=False).to_csv(output_dir / "cross_validation_summary.csv", index=False)
    folds_frame.to_csv(output_dir / "cross_validation_folds.csv", index=False)
    parameters.to_csv(output_dir / "selected_hyperparameters.csv", index=False)
    assignments.to_csv(output_dir / "cross_validation_assignments.csv", index=False)
    with (output_dir / "selection_decision.json").open("w", encoding="utf-8") as handle:
        json.dump(selected, handle, indent=2, default=float)
    joblib.dump(candidates, output_dir / "tuned_candidate_pipelines.joblib", compress=3)
    return TrainingResult(candidates, summary, folds_frame, parameters, selected, selected_pipeline)

