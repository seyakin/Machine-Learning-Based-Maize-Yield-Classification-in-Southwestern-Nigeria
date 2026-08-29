import numpy as np
import pandas as pd

from maize_yield.spatial_features import aggregate_power_months, inverse_isda_transform


def test_isda_inverse_transforms_follow_official_metadata():
    np.testing.assert_allclose(inverse_isda_transform(np.array([0.0, 100.0]), "nitrogen"), np.expm1([0.0, 1.0]))
    np.testing.assert_allclose(inverse_isda_transform(np.array([0.0, 10.0]), "phosphorus"), np.expm1([0.0, 1.0]))
    np.testing.assert_allclose(inverse_isda_transform(np.array([55.0]), "soil_ph"), [5.5])


def test_power_aggregation_averages_grid_cells_before_summing_rainfall():
    monthly = pd.DataFrame({
        "state": ["Ogun"] * 4,
        "grid_id": ["a", "b", "a", "b"],
        "year": [2020] * 4,
        "month": [4, 4, 5, 5],
        "T2M": [26.0, 28.0, 28.0, 30.0],
        "RH2M": [70.0, 72.0, 72.0, 74.0],
        "PRECTOTCORR": [2.0, 4.0, 3.0, 5.0],
    })
    result = aggregate_power_months(monthly, [4, 5]).iloc[0]
    assert result["temperature"] == 28.0
    assert result["humidity"] == 72.0
    assert result["rainfall"] == 214.0
    assert result["power_grid_cells"] == 2

