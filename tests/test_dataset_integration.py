from pathlib import Path

import pandas as pd
import pytest


@pytest.mark.skipif(not Path("data/processed/southwest_maize_state_year.csv").exists(), reason="processed public panel not built")
def test_real_processed_panel_has_expected_scope_and_no_missing_values():
    panel = pd.read_csv("data/processed/southwest_maize_state_year.csv")
    assert panel.shape == (150, 16)
    assert panel["harvest_year"].min() == 1999
    assert panel["harvest_year"].max() == 2023
    assert panel.isna().sum().sum() == 0
    assert panel.loc[panel.split.eq("development"), "yield_class"].value_counts().to_dict() == {"Low": 40, "Moderate": 40, "High": 40}

