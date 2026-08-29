import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from maize_yield.config import CORE_FEATURES
from maize_yield.models import model_registry
from maize_yield.preprocessing import build_preprocessor


def toy_data():
    rng = np.random.default_rng(17)
    frame = pd.DataFrame(rng.normal(size=(18, len(CORE_FEATURES))), columns=CORE_FEATURES)
    frame["state"] = ["Ogun", "Oyo", "Ondo"] * 6
    target = np.tile([0, 1, 2], 6)
    return frame, target


def test_registry_contains_all_requested_classifiers():
    registry = model_registry(20260827)
    assert set(registry) == {
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Support Vector Machine",
        "XGBoost",
    }


@pytest.mark.parametrize("name", [
    "Logistic Regression", "Decision Tree", "Random Forest", "Support Vector Machine", "XGBoost"
])
def test_every_requested_model_exposes_three_class_probabilities(name):
    frame, target = toy_data()
    model = model_registry(20260827)[name]
    pipeline = Pipeline([
        ("preprocess", build_preprocessor("core", model.scale_numeric)),
        ("model", model.estimator),
    ])
    pipeline.fit(frame, target)
    probability = pipeline.predict_proba(frame.iloc[:2])
    assert probability.shape == (2, 3)
    np.testing.assert_allclose(probability.sum(axis=1), 1.0, atol=1e-6)

