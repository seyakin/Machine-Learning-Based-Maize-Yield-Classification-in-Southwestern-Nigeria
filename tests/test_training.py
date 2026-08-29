import numpy as np
import pandas as pd

from maize_yield.splits import make_grouped_cv
from maize_yield.training import select_best_model


def test_grouped_cv_never_splits_one_year_across_folds():
    years = np.repeat(np.arange(2000, 2010), 6)
    target = np.tile([0, 1, 2, 0, 1, 2], 10)
    cv = make_grouped_cv(5, 20260827)
    for train, validation in cv.split(np.zeros((len(target), 1)), target, years):
        assert set(years[train]).isdisjoint(set(years[validation]))


def test_selection_uses_one_standard_error_then_auc_variability_and_simplicity():
    summary = pd.DataFrame([
        {"model": "Random Forest", "specification": "core", "mean_macro_f1": .70, "std_macro_f1": .10, "mean_roc_auc": .79, "complexity_rank": 3},
        {"model": "Logistic Regression", "specification": "core", "mean_macro_f1": .68, "std_macro_f1": .04, "mean_roc_auc": .84, "complexity_rank": 1},
        {"model": "Decision Tree", "specification": "core", "mean_macro_f1": .60, "std_macro_f1": .02, "mean_roc_auc": .70, "complexity_rank": 2},
    ])
    selected = select_best_model(summary, folds=5)
    assert selected["model"] == "Logistic Regression"

