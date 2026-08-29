import numpy as np
import pandas as pd

from maize_yield.config import CORE_FEATURES
from maize_yield.preprocessing import build_preprocessor, missingness_table, physical_range_flags


def test_extended_preprocessor_handles_missing_values_and_unseen_state():
    train = pd.DataFrame({feature: [1.0, 2.0, 3.0] for feature in CORE_FEATURES})
    train.loc[1, "nitrogen"] = np.nan
    train["state"] = ["Ogun", "Oyo", "Ondo"]
    transformer = build_preprocessor("extended", True)
    fitted = transformer.fit(train)
    test = train.iloc[[0]].copy(); test["state"] = "Ekiti"
    transformed = fitted.transform(test)
    assert np.isfinite(transformed).all()


def test_quality_audits_are_explicit():
    frame = pd.DataFrame({"nitrogen": [-1.0, 2.0], "rainfall": [100.0, np.nan]})
    assert missingness_table(frame).set_index("variable").loc["rainfall", "missing_count"] == 1
    assert physical_range_flags(frame).iloc[0]["variable"] == "nitrogen"

