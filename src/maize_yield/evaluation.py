"""Grouped out of fold evidence, independent validation, uncertainty, and interpretation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize

from .config import (
    CLASS_LABELS,
    CLASS_TO_INT,
    CLIMATE_FEATURES,
    CORE_FEATURES,
    SOIL_FEATURES,
)
from .preprocessing import build_preprocessor
from .splits import YieldThresholds, assign_yield_class, learn_thresholds, make_grouped_cv

LABEL_CODES = np.arange(len(CLASS_LABELS))


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probability: np.ndarray,
) -> tuple[dict[str, float], pd.DataFrame]:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABEL_CODES, zero_division=0
    )
    overall = {
        "n": float(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, labels=LABEL_CODES, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, labels=LABEL_CODES, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=LABEL_CODES, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, labels=LABEL_CODES, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, labels=LABEL_CODES, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, labels=LABEL_CODES, average="weighted", zero_division=0)),
        "log_loss": float(log_loss(y_true, probability, labels=LABEL_CODES)),
    }
    one_hot = label_binarize(y_true, classes=LABEL_CODES)
    overall["multiclass_brier_score"] = float(np.mean(np.sum((one_hot - probability) ** 2, axis=1)))
    if len(np.unique(y_true)) == len(LABEL_CODES):
        overall["roc_auc_macro_ovr"] = float(
            roc_auc_score(y_true, probability, labels=LABEL_CODES, average="macro", multi_class="ovr")
        )
    else:
        overall["roc_auc_macro_ovr"] = float("nan")
    ap_values = []
    for class_code in LABEL_CODES:
        binary = (y_true == class_code).astype(int)
        if np.unique(binary).size == 2:
            ap_values.append(average_precision_score(binary, probability[:, class_code]))
    overall["average_precision_macro"] = float(np.mean(ap_values)) if ap_values else float("nan")
    per_class = pd.DataFrame(
        {
            "class_code": LABEL_CODES,
            "yield_class": CLASS_LABELS,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support.astype(int),
        }
    )
    return overall, per_class


def cluster_bootstrap_indices(
    groups: np.ndarray,
    replicates: int,
    random_state: int,
) -> list[np.ndarray]:
    groups = np.asarray(groups)
    unique = np.unique(groups)
    rng = np.random.default_rng(random_state)
    output = []
    for _ in range(replicates):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        output.append(np.concatenate([np.flatnonzero(groups == group) for group in sampled]))
    return output


def cluster_bootstrap_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probability: np.ndarray,
    groups: np.ndarray,
    replicates: int,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, float | int]] = []
    for replicate, indices in enumerate(cluster_bootstrap_indices(groups, replicates, random_state), start=1):
        metrics, _ = classification_metrics(y_true[indices], y_pred[indices], probability[indices])
        rows.append({"replicate": replicate, **metrics})
    distributions = pd.DataFrame(rows)
    summary = []
    for metric in [
        "accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro",
        "roc_auc_macro_ovr", "average_precision_macro", "log_loss", "multiclass_brier_score",
    ]:
        valid = distributions[metric].dropna()
        summary.append(
            {
                "metric": metric,
                "bootstrap_valid_replicates": int(len(valid)),
                "estimate_mean": float(valid.mean()) if len(valid) else np.nan,
                "ci_95_lower": float(valid.quantile(.025)) if len(valid) else np.nan,
                "ci_95_upper": float(valid.quantile(.975)) if len(valid) else np.nan,
            }
        )
    return pd.DataFrame(summary), distributions


def _save_figure(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def evaluate_oof_candidates(
    panel: pd.DataFrame,
    candidates: dict[tuple[str, str], Pipeline],
    output_dir: Path | str,
    random_state: int,
    cv_folds: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    development = panel[panel["split"].eq("development")].reset_index(drop=True)
    X = development[[*CORE_FEATURES, "state"]]
    y = development["yield_class"].map(CLASS_TO_INT).to_numpy(dtype=int)
    groups = development["harvest_year"].to_numpy()
    overall_rows, class_rows, prediction_rows = [], [], []
    for (model, specification), pipeline in candidates.items():
        cv = make_grouped_cv(cv_folds, random_state)
        probability = cross_val_predict(
            clone(pipeline), X, y, groups=groups, cv=cv, method="predict_proba", n_jobs=-1
        )
        prediction = probability.argmax(axis=1)
        overall, per_class = classification_metrics(y, prediction, probability)
        overall_rows.append({"model": model, "specification": specification, **overall})
        per_class.insert(0, "specification", specification)
        per_class.insert(0, "model", model)
        class_rows.append(per_class)
        for index in range(len(development)):
            prediction_rows.append(
                {
                    "model": model,
                    "specification": specification,
                    "state": development.loc[index, "state"],
                    "harvest_year": int(development.loc[index, "harvest_year"]),
                    "actual_code": int(y[index]),
                    "predicted_code": int(prediction[index]),
                    **{f"probability_{label.lower()}": probability[index, code] for code, label in enumerate(CLASS_LABELS)},
                }
            )
    overall_frame = pd.DataFrame(overall_rows).sort_values("f1_macro", ascending=False)
    class_frame = pd.concat(class_rows, ignore_index=True)
    overall_frame.to_csv(output_dir / "oof_candidate_overall_metrics.csv", index=False)
    class_frame.to_csv(output_dir / "oof_candidate_per_class_metrics.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(output_dir / "oof_candidate_predictions.csv", index=False)
    return overall_frame, class_frame


def _curve_tables(y_true: np.ndarray, probability: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    roc_rows, pr_rows = [], []
    for class_code, label in enumerate(CLASS_LABELS):
        binary = (y_true == class_code).astype(int)
        false_positive, true_positive, thresholds = roc_curve(binary, probability[:, class_code])
        for fpr, tpr, threshold in zip(false_positive, true_positive, thresholds):
            roc_rows.append({"yield_class": label, "false_positive_rate": fpr, "true_positive_rate": tpr, "threshold": threshold})
        precision, recall, thresholds_pr = precision_recall_curve(binary, probability[:, class_code])
        padded = np.r_[thresholds_pr, np.nan]
        for p_value, r_value, threshold in zip(precision, recall, padded):
            pr_rows.append({"yield_class": label, "precision": p_value, "recall": r_value, "threshold": threshold})
    return pd.DataFrame(roc_rows), pd.DataFrame(pr_rows)


def _validation_block(
    name: str,
    frame: pd.DataFrame,
    pipeline: Pipeline,
    thresholds: YieldThresholds,
    output_dir: Path,
) -> tuple[dict[str, Any], pd.DataFrame]:
    y = pd.Series(assign_yield_class(frame["maize_yield_t_ha"], thresholds)).map(CLASS_TO_INT).to_numpy(dtype=int)
    X = frame[[*CORE_FEATURES, "state"]]
    probability = pipeline.predict_proba(X)
    prediction = pipeline.predict(X).astype(int)
    overall, per_class = classification_metrics(y, prediction, probability)
    overall = {"validation": name, **overall}
    per_class.insert(0, "validation", name)
    predictions = frame[[column for column in ["external_id", "state", "harvest_year", "maize_yield_t_ha"] if column in frame]].copy()
    predictions["actual_code"] = y
    predictions["actual_class"] = [CLASS_LABELS[value] for value in y]
    predictions["predicted_code"] = prediction
    predictions["predicted_class"] = [CLASS_LABELS[value] for value in prediction]
    for code, label in enumerate(CLASS_LABELS):
        predictions[f"probability_{label.lower()}"] = probability[:, code]
    predictions.to_csv(output_dir / f"{name}_predictions.csv", index=False)
    return overall, per_class


def feature_ablation_cv(
    panel: pd.DataFrame,
    selected_pipeline: Pipeline,
    random_state: int,
    cv_folds: int,
) -> pd.DataFrame:
    development = panel[panel["split"].eq("development")].reset_index(drop=True)
    X = development[[*CORE_FEATURES, "state"]]
    y = development["yield_class"].map(CLASS_TO_INT).to_numpy(dtype=int)
    groups = development["harvest_year"].to_numpy()
    model = clone(selected_pipeline.named_steps["model"])
    rows = []
    configurations = [
        ("soil_only", SOIL_FEATURES, False),
        ("climate_only", CLIMATE_FEATURES, False),
        ("combined_core", CORE_FEATURES, False),
        ("combined_plus_state", CORE_FEATURES, True),
    ]
    for name, features, include_state in configurations:
        specification = "extended" if include_state else ("soil_only" if name == "soil_only" else "climate_only" if name == "climate_only" else "core")
        scale = selected_pipeline.named_steps["preprocess"].named_transformers_["numeric"].named_steps.get("scaler") is not None
        pipeline = Pipeline([
            ("preprocess", build_preprocessor(specification, scale, features)),
            ("model", clone(model)),
        ])
        cv = make_grouped_cv(cv_folds, random_state)
        scores = cross_validate(
            pipeline, X, y, groups=groups, cv=cv,
            scoring={"macro_f1": "f1_macro", "roc_auc": "roc_auc_ovr"}, n_jobs=-1,
        )
        rows.append(
            {
                "feature_set": name,
                "predictor_count_before_encoding": len(features) + int(include_state),
                "mean_macro_f1": float(scores["test_macro_f1"].mean()),
                "std_macro_f1": float(scores["test_macro_f1"].std(ddof=1)),
                "mean_roc_auc": float(scores["test_roc_auc"].mean()),
                "std_roc_auc": float(scores["test_roc_auc"].std(ddof=1)),
            }
        )
    return pd.DataFrame(rows)


def evaluate_selected_model(
    panel: pd.DataFrame,
    external: pd.DataFrame,
    selected_pipeline: Pipeline,
    thresholds: YieldThresholds,
    output_dir: Path | str,
    figure_dir: Path | str,
    random_state: int,
    cv_folds: int,
    bootstrap_replicates: int,
) -> dict[str, Any]:
    output_dir, figure_dir = Path(output_dir), Path(figure_dir)
    output_dir.mkdir(parents=True, exist_ok=True); figure_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    development = panel[panel["split"].eq("development")].reset_index(drop=True)
    test = panel[panel["split"].eq("test")].reset_index(drop=True)
    X_test = test[[*CORE_FEATURES, "state"]]
    y_test = test["yield_class"].map(CLASS_TO_INT).to_numpy(dtype=int)
    probability = selected_pipeline.predict_proba(X_test)
    prediction = selected_pipeline.predict(X_test).astype(int)
    overall, per_class = classification_metrics(y_test, prediction, probability)
    pd.DataFrame([overall]).to_csv(output_dir / "independent_test_overall_metrics.csv", index=False)
    per_class.to_csv(output_dir / "independent_test_per_class_metrics.csv", index=False)
    test_predictions = test[["state", "harvest_year", "maize_yield_t_ha", "yield_class"]].copy()
    test_predictions["predicted_class"] = [CLASS_LABELS[value] for value in prediction]
    for code, label in enumerate(CLASS_LABELS):
        test_predictions[f"probability_{label.lower()}"] = probability[:, code]
    test_predictions.to_csv(output_dir / "independent_test_predictions.csv", index=False)

    matrix = confusion_matrix(y_test, prediction, labels=LABEL_CODES)
    row_percent = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1) * 100
    pd.DataFrame(matrix, index=CLASS_LABELS, columns=CLASS_LABELS).to_csv(output_dir / "independent_test_confusion_counts.csv")
    pd.DataFrame(row_percent, index=CLASS_LABELS, columns=CLASS_LABELS).to_csv(output_dir / "independent_test_confusion_row_percent.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_LABELS, yticklabels=CLASS_LABELS, cbar=False, ax=axes[0])
    axes[0].set(xlabel="Predicted class", ylabel="Observed class", title="Independent test counts")
    sns.heatmap(row_percent, annot=True, fmt=".1f", cmap="YlGnBu", xticklabels=CLASS_LABELS, yticklabels=CLASS_LABELS, cbar=False, ax=axes[1])
    axes[1].set(xlabel="Predicted class", ylabel="Observed class", title="Row percentage")
    fig.tight_layout(); _save_figure(fig, figure_dir / "figure_4_10_test_confusion_matrices.png")

    roc_table, pr_table = _curve_tables(y_test, probability)
    roc_table.to_csv(output_dir / "independent_test_roc_curve.csv", index=False)
    pr_table.to_csv(output_dir / "independent_test_precision_recall_curve.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
    for label in CLASS_LABELS:
        subset = roc_table[roc_table["yield_class"].eq(label)]
        axes[0].plot(subset["false_positive_rate"], subset["true_positive_rate"], label=label)
        subset = pr_table[pr_table["yield_class"].eq(label)]
        axes[1].plot(subset["recall"], subset["precision"], label=label)
    axes[0].plot([0, 1], [0, 1], color="0.5", linestyle=":")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="One versus rest ROC curves")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="One versus rest precision recall curves")
    for ax in axes: ax.legend(title="Yield class")
    fig.tight_layout(); _save_figure(fig, figure_dir / "figure_4_11_test_roc_and_precision_recall.png")

    calibration_rows = []
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for class_code, label in enumerate(CLASS_LABELS):
        observed, predicted_bin = calibration_curve((y_test == class_code).astype(int), probability[:, class_code], n_bins=5, strategy="quantile")
        for p_value, o_value in zip(predicted_bin, observed):
            calibration_rows.append({"yield_class": label, "mean_predicted_probability": p_value, "observed_fraction": o_value})
        ax.plot(predicted_bin, observed, marker="o", label=label)
    ax.plot([0, 1], [0, 1], color="0.5", linestyle=":")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed fraction", title="Independent test calibration by class")
    ax.legend(title="Yield class")
    pd.DataFrame(calibration_rows).to_csv(output_dir / "independent_test_calibration.csv", index=False)
    _save_figure(fig, figure_dir / "figure_4_12_test_calibration.png")

    interval_summary, interval_distributions = cluster_bootstrap_metrics(
        y_test, prediction, probability, test["harvest_year"].to_numpy(), bootstrap_replicates, random_state
    )
    interval_summary.to_csv(output_dir / "independent_test_year_cluster_bootstrap_ci.csv", index=False)
    interval_distributions.to_csv(output_dir / "independent_test_year_cluster_bootstrap_replicates.csv", index=False)

    importance = permutation_importance(
        selected_pipeline, X_test, y_test, scoring="f1_macro", n_repeats=50,
        random_state=random_state, n_jobs=-1,
    )
    importance_frame = pd.DataFrame(
        {
            "feature": X_test.columns,
            "importance_mean_macro_f1_decrease": importance.importances_mean,
            "importance_sd": importance.importances_std,
        }
    ).sort_values("importance_mean_macro_f1_decrease", ascending=False)
    importance_frame.to_csv(output_dir / "selected_model_permutation_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    chart = importance_frame.sort_values("importance_mean_macro_f1_decrease")
    ax.barh(chart["feature"], chart["importance_mean_macro_f1_decrease"], xerr=chart["importance_sd"], color="#0072B2", alpha=.85)
    ax.axvline(0, color="0.3", linewidth=.7)
    ax.set(xlabel="Decrease in macro F1 after permutation", ylabel="", title="Selected model permutation importance on independent test data")
    _save_figure(fig, figure_dir / "figure_4_13_permutation_importance.png")

    temporal_train = panel[panel["harvest_year"].le(2019)].copy()
    temporal_test = panel[panel["harvest_year"].ge(2020)].copy()
    temporal_thresholds = learn_thresholds(temporal_train["maize_yield_t_ha"])
    y_temporal_train = pd.Series(assign_yield_class(temporal_train["maize_yield_t_ha"], temporal_thresholds)).map(CLASS_TO_INT).to_numpy(dtype=int)
    temporal_pipeline = clone(selected_pipeline)
    temporal_pipeline.fit(temporal_train[[*CORE_FEATURES, "state"]], y_temporal_train)
    temporal_overall, temporal_class = _validation_block("temporal_2020_2023", temporal_test, temporal_pipeline, temporal_thresholds, output_dir)
    external_overall, external_class = _validation_block("external_grow_africa", external, selected_pipeline, thresholds, output_dir)
    pd.DataFrame([temporal_overall, external_overall]).to_csv(output_dir / "secondary_validation_overall_metrics.csv", index=False)
    pd.concat([temporal_class, external_class], ignore_index=True).to_csv(output_dir / "secondary_validation_per_class_metrics.csv", index=False)

    ablation = feature_ablation_cv(panel, selected_pipeline, random_state, cv_folds)
    ablation.to_csv(output_dir / "feature_set_ablation_cross_validation.csv", index=False)
    return {
        "independent_test": overall,
        "temporal": temporal_overall,
        "external": external_overall,
        "bootstrap": interval_summary.to_dict("records"),
    }


def plot_cv_model_comparison(summary: pd.DataFrame, figure_path: Path | str) -> None:
    requested = summary[~summary["model"].eq("Dummy prior baseline")].copy()
    requested["label"] = requested["model"] + "\n" + requested["specification"]
    requested = requested.sort_values("mean_macro_f1", ascending=True)
    fig, ax = plt.subplots(figsize=(8.0, 5.4))
    ax.barh(requested["label"], requested["mean_macro_f1"], xerr=requested["std_macro_f1"], color="#56B4E9", ecolor="0.35")
    ax.set(xlabel="Grouped cross validated macro F1, mean plus or minus SD", ylabel="", title="Five model comparison under core and extended specifications", xlim=(0, 1))
    _save_figure(fig, Path(figure_path))

