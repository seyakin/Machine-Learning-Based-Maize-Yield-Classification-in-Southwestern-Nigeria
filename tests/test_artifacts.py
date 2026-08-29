import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from maize_yield.artifacts import load_model_bundle, save_model_bundle


def test_saved_model_predictions_match_memory_model(tmp_path: Path):
    frame = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]})
    target = np.array([0, 1, 1, 2])
    model = DummyClassifier(strategy="prior").fit(frame, target)
    model_path = tmp_path / "model.joblib"
    metadata_path = tmp_path / "metadata.json"
    save_model_bundle(model, {"schema_version": "1.0", "feature_order": ["x"]}, model_path, metadata_path)
    loaded, metadata = load_model_bundle(model_path, metadata_path)
    np.testing.assert_array_equal(model.predict(frame), loaded.predict(frame))
    assert metadata["schema_version"] == "1.0"
    assert len(metadata["model_sha256"]) == 64


def test_deployment_metadata_distinguishes_evaluation_fit_from_final_refit():
    root = Path(__file__).resolve().parents[1]
    metadata = json.loads((root / "models" / "model_metadata.json").read_text(encoding="utf-8"))

    assert metadata["deployment_fit_rows"] == 150
    assert metadata["independent_evaluation_fit_rows"] == 120
    assert metadata["deployment_refit_after_evaluation"] is True
    assert len(metadata["source_code_sha256"]) == 64
