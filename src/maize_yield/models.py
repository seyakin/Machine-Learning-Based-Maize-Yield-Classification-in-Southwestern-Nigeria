"""Requested classifiers and bounded, auditable hyperparameter spaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator: BaseEstimator
    search_space: dict[str, list[Any]]
    scale_numeric: bool
    complexity_rank: int


def model_registry(random_state: int) -> dict[str, ModelSpec]:
    specs = [
        ModelSpec(
            "Logistic Regression",
            LogisticRegression(solver="lbfgs", max_iter=5000, random_state=random_state),
            {
                "model__C": np.logspace(-2, 2, 9).tolist(),
                "model__class_weight": [None, "balanced"],
            },
            True,
            1,
        ),
        ModelSpec(
            "Decision Tree",
            DecisionTreeClassifier(random_state=random_state),
            {
                "model__criterion": ["gini", "entropy", "log_loss"],
                "model__max_depth": [2, 3, 4, 5, 7, None],
                "model__min_samples_leaf": [1, 2, 4, 6, 10],
                "model__min_samples_split": [2, 5, 10, 15],
                "model__class_weight": [None, "balanced"],
                "model__ccp_alpha": [0.0, 0.001, 0.005, 0.01],
            },
            False,
            2,
        ),
        ModelSpec(
            "Random Forest",
            RandomForestClassifier(random_state=random_state, n_jobs=1),
            {
                "model__n_estimators": [200, 400, 600],
                "model__max_depth": [3, 5, 8, None],
                "model__min_samples_leaf": [1, 2, 4, 6],
                "model__min_samples_split": [2, 5, 10],
                "model__max_features": ["sqrt", "log2", 0.7],
                "model__class_weight": [None, "balanced", "balanced_subsample"],
            },
            False,
            3,
        ),
        ModelSpec(
            "Support Vector Machine",
            SVC(probability=True, random_state=random_state),
            {
                "model__kernel": ["rbf", "linear", "poly"],
                "model__C": [0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0],
                "model__gamma": ["scale", "auto", 0.01, 0.05, 0.1, 0.5],
                "model__degree": [2, 3],
                "model__class_weight": [None, "balanced"],
            },
            True,
            4,
        ),
        ModelSpec(
            "XGBoost",
            XGBClassifier(
                objective="multi:softprob",
                num_class=3,
                eval_metric="mlogloss",
                tree_method="hist",
                random_state=random_state,
                n_jobs=1,
                verbosity=0,
            ),
            {
                "model__n_estimators": [100, 200, 350, 500],
                "model__max_depth": [2, 3, 4, 5],
                "model__learning_rate": [0.02, 0.05, 0.1, 0.2],
                "model__min_child_weight": [1, 3, 5, 8],
                "model__subsample": [0.7, 0.85, 1.0],
                "model__colsample_bytree": [0.7, 0.85, 1.0],
                "model__reg_lambda": [1.0, 5.0, 10.0],
                "model__reg_alpha": [0.0, 0.1, 0.5],
            },
            False,
            5,
        ),
    ]
    return {spec.name: spec for spec in specs}

