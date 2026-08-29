import pandas as pd

from maize_yield.schema import validate_prediction_frame


def metadata():
    return {
        "numeric_features": ["nitrogen", "phosphorus", "potassium", "temperature", "humidity", "soil_ph", "rainfall"],
        "categorical_features": ["state"],
        "allowed_states": ["Ekiti", "Lagos", "Ogun", "Ondo", "Osun", "Oyo"],
        "observed_training_ranges": {name: {"minimum": 0.0, "maximum": 100.0} for name in ["nitrogen", "phosphorus", "potassium", "temperature", "humidity", "soil_ph", "rainfall"]},
        "advisory_physical_ranges": {
            "nitrogen": {"minimum": 0.0, "maximum": 15.0}, "phosphorus": {"minimum": 0.0, "maximum": 250.0},
            "potassium": {"minimum": 0.0, "maximum": 1500.0}, "temperature": {"minimum": 10.0, "maximum": 45.0},
            "humidity": {"minimum": 0.0, "maximum": 100.0}, "soil_ph": {"minimum": 3.0, "maximum": 10.0},
            "rainfall": {"minimum": 0.0, "maximum": 4000.0},
        },
    }


def valid_frame():
    return pd.DataFrame([{"nitrogen": 1.2, "phosphorus": 12.0, "potassium": 85.0, "temperature": 27.5, "humidity": 74.0, "soil_ph": 6.2, "rainfall": 98.0, "state": "Ogun"}])


def test_valid_record_passes():
    report = validate_prediction_frame(valid_frame(), metadata())
    assert report.errors == []


def test_impossible_value_is_error_and_extrapolation_is_warning():
    frame = valid_frame().assign(humidity=120.0, rainfall=1000.0)
    report = validate_prediction_frame(frame, metadata())
    assert any(issue.field == "humidity" for issue in report.errors)
    assert any(issue.field == "rainfall" for issue in report.warnings)

