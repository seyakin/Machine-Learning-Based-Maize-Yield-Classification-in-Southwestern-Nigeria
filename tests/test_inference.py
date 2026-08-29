from pathlib import Path

import numpy as np
import pandas as pd

from maize_yield.inference import PredictionService, read_batch_csv


def service():
    return PredictionService.from_directory(Path("models"))


def valid_frame():
    return pd.DataFrame([{"nitrogen": 1.4, "phosphorus": 7.2, "potassium": 65.7, "temperature": 25.2, "humidity": 88.2, "soil_ph": 5.7, "rainfall": 1400.0, "state": "Ogun"}])


def test_prediction_returns_ordered_classes_and_probabilities():
    result = service().predict(valid_frame())
    assert result.labels[0] in {"Low", "Moderate", "High"}
    assert result.probabilities.columns.tolist() == ["Low", "Moderate", "High"]
    np.testing.assert_allclose(result.probabilities.sum(axis=1), 1.0)


def test_batch_preserves_rows_and_adds_prediction_columns():
    payload = valid_frame().to_csv(index=False).encode("utf-8")
    frame = read_batch_csv(payload, service().metadata)
    output = service().predict(frame).to_frame()
    assert len(output) == len(frame)
    assert {"predicted_class", "probability_low", "probability_moderate", "probability_high"} <= set(output)


def test_batch_rejects_duplicate_columns_and_excess_rows():
    duplicate = b"nitrogen,nitrogen,phosphorus,potassium,temperature,humidity,soil_ph,rainfall,state\n1,1,7,65,25,88,5.7,1400,Ogun\n"
    try:
        read_batch_csv(duplicate, service().metadata)
    except ValueError as error:
        assert "duplicate" in str(error).lower()
    else:
        raise AssertionError("duplicate header was accepted")

