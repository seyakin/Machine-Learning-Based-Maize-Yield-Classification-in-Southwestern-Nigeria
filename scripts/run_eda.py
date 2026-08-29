#!/usr/bin/env python3
from pathlib import Path

import pandas as pd

from maize_yield.eda import generate_eda

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    panel = pd.read_csv(ROOT / "data" / "processed" / "southwest_maize_state_year.csv")
    tables, figures = generate_eda(
        panel,
        ROOT / "results" / "tables",
        ROOT / "results" / "figures",
        ROOT / "data" / "raw" / "geoBoundaries-NGA-ADM1.geojson",
        ROOT / "data" / "processed" / "southwest_maize_external_validation.csv",
        ROOT / "data" / "processed" / "yield_class_thresholds.json",
    )
    print(f"Generated {len(tables)} EDA tables and {len(figures)} EDA figures.")

