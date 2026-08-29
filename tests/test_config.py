from pathlib import Path

from maize_yield.config import CORE_FEATURES, SOUTHWEST_STATES, load_project_config


def test_project_config_freezes_approved_design():
    config = load_project_config(Path("config/project.yaml"))
    assert CORE_FEATURES == ("nitrogen", "phosphorus", "potassium", "temperature", "humidity", "soil_ph", "rainfall")
    assert SOUTHWEST_STATES == ("Ekiti", "Lagos", "Ogun", "Ondo", "Osun", "Oyo")
    assert config.random_seed == 20260827
    assert config.primary_test_years == (1999, 2004, 2009, 2014, 2019)
    assert config.cv_folds == 5

