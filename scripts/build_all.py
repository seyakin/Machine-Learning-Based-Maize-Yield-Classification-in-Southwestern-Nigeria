#!/usr/bin/env python3
"""Rebuild derived data, exploratory outputs, models, and validations."""

import argparse
from pathlib import Path

import pandas as pd

from build_dataset import build
from maize_yield.eda import generate_eda
from train_and_evaluate import main as train_and_evaluate

ROOT = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-processed", action="store_true")
    arguments = parser.parse_args()
    if arguments.from_processed:
        panel = pd.read_csv(ROOT / "data" / "processed" / "southwest_maize_state_year.csv")
    else:
        panel = build(refresh_soil=False)
    generate_eda(
        panel,
        ROOT / "results" / "tables",
        ROOT / "results" / "figures",
        ROOT / "data" / "raw" / "geoBoundaries-NGA-ADM1.geojson",
        ROOT / "data" / "processed" / "southwest_maize_external_validation.csv",
        ROOT / "data" / "processed" / "yield_class_thresholds.json",
    )
    train_and_evaluate()
