# Maize Data and Model Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible public data pipeline and leakage safe multiclass modelling workflow for maize yield levels in the six Southwestern Nigerian states.

**Architecture:** Source specific loaders create normalised yield, soil, climate, and boundary tables. A deterministic feature builder joins these into a state harvest year panel, while scikit learn pipelines own all learned transformations, grouped cross validation, model tuning, and evaluation. Every table and figure is exported from machine readable results so the thesis and application consume the same evidence.

**Tech Stack:** Python 3.11, pandas, NumPy, scikit learn, XGBoost, GeoPandas, Rasterio, Shapely, Requests, PyYAML, Matplotlib, Seaborn, Joblib, Pytest

**Spec:** `docs/superpowers/specs/2026-08-27-maize-yield-phd-thesis-and-app-design.md`

## Global Constraints

- Use the public GROW Africa Database version 1.0 primary panel for Ekiti, Lagos, Ogun, Ondo, Osun, and Oyo from 1999 through 2023.
- Use exactly `nitrogen`, `phosphorus`, `potassium`, `temperature`, `humidity`, `soil_ph`, and `rainfall` as core predictors.
- Fit all thresholds, imputers, scalers, encoders, and model parameters on training data only.
- Hold out years 1999, 2004, 2009, 2014, and 2019 for the primary independent test.
- Use five fold StratifiedGroupKFold with `harvest_year` as the group for development data tuning.
- Compare Logistic Regression, Decision Tree, Random Forest, Support Vector Machine, and XGBoost, with macro F1 as the primary selection metric.
- Set and record every random seed as `20260827`.
- Preserve raw files unchanged and record URL, DOI, retrieval date, licence, checksum, units, spatial resolution, temporal coverage, and transformation.
- Do not use primary test performance to select a model or alter a preprocessing decision.
- Export all numerical outputs as CSV or JSON before creating narrative results.

## File Structure

```text
maize_yield_phd_project/
├── pyproject.toml                         # package metadata and pytest configuration
├── requirements.txt                      # pinned runtime dependencies
├── requirements-dev.txt                  # pinned test and quality dependencies
├── config/
│   ├── project.yaml                      # fixed modelling and path configuration
│   └── sources.yaml                      # public source metadata and retrieval endpoints
├── data/
│   ├── README.md                         # provenance and regeneration instructions
│   ├── source_manifest.csv               # checksums and licences
│   ├── raw/                              # unchanged downloads, excluded from release when large
│   ├── interim/                          # normalised source tables
│   └── processed/
│       └── southwest_maize_state_year.csv
├── src/maize_yield/
│   ├── __init__.py
│   ├── config.py                         # validated configuration objects
│   ├── provenance.py                     # download and checksum utilities
│   ├── grow_africa.py                    # yield source ingestion
│   ├── spatial_features.py               # iSDAsoil and NASA POWER aggregation
│   ├── dataset.py                        # analytical panel construction
│   ├── splits.py                         # grouped partitions and class thresholds
│   ├── preprocessing.py                  # leakage safe transformers
│   ├── eda.py                            # descriptive tables and figures
│   ├── models.py                         # model registry and search spaces
│   ├── training.py                       # grouped cross validation and selection
│   ├── evaluation.py                     # test metrics, curves, uncertainty, sensitivity
│   └── artifacts.py                      # serialisation and metadata checksums
├── scripts/
│   ├── download_public_data.py
│   ├── build_dataset.py
│   ├── run_eda.py
│   ├── train_models.py
│   ├── evaluate_models.py
│   └── build_all.py
├── tests/
│   ├── conftest.py
│   ├── fixtures/
│   │   ├── grow_africa_sample.csv
│   │   └── analytical_sample.csv
│   ├── test_config.py
│   ├── test_provenance.py
│   ├── test_grow_africa.py
│   ├── test_spatial_features.py
│   ├── test_dataset.py
│   ├── test_splits.py
│   ├── test_preprocessing.py
│   ├── test_models.py
│   ├── test_training.py
│   ├── test_evaluation.py
│   └── test_rebuild.py
├── models/
│   ├── best_pipeline.joblib
│   └── model_metadata.json
└── results/
    ├── metrics/
    ├── tables/
    └── figures/
```

---

### Task 1: Establish the Tested Project Contract

**Files:**
- Create: `pyproject.toml`
- Create: `requirements.txt`
- Create: `requirements-dev.txt`
- Create: `config/project.yaml`
- Create: `src/maize_yield/__init__.py`
- Create: `src/maize_yield/config.py`
- Create: `tests/conftest.py`
- Create: `tests/test_config.py`

**Interfaces:**
- Consumes: approved design specification
- Produces: `ProjectConfig`, `load_project_config(path: Path) -> ProjectConfig`, `CORE_FEATURES`, `SOUTHWEST_STATES`, and `RANDOM_SEED`

- [ ] **Step 1: Write the failing configuration test**

```python
from pathlib import Path

from maize_yield.config import CORE_FEATURES, SOUTHWEST_STATES, load_project_config


def test_project_config_freezes_approved_design():
    cfg = load_project_config(Path("config/project.yaml"))
    assert tuple(CORE_FEATURES) == (
        "nitrogen", "phosphorus", "potassium", "temperature",
        "humidity", "soil_ph", "rainfall",
    )
    assert tuple(SOUTHWEST_STATES) == (
        "Ekiti", "Lagos", "Ogun", "Ondo", "Osun", "Oyo",
    )
    assert cfg.random_seed == 20260827
    assert tuple(cfg.primary_test_years) == (1999, 2004, 2009, 2014, 2019)
    assert cfg.cv_folds == 5
```

- [ ] **Step 2: Run the focused test and confirm the missing package failure**

Run: `python -m pytest tests/test_config.py -v`  
Expected: FAIL with `ModuleNotFoundError: No module named 'maize_yield'`.

- [ ] **Step 3: Implement the immutable configuration contract**

Create `ProjectConfig` as a frozen dataclass with `random_seed`, `primary_test_years`, `cv_folds`, `growing_season_months`, `sensitivity_season_months`, and `output_root`. Parse YAML with explicit type and value checks. Set the primary season to months 4 through 10 and sensitivity season to months 3 through 11. Reject duplicate years, folds below 3, and unknown state names.

Use these exact dependency families in `requirements.txt`: pandas, numpy, scikit learn, xgboost, geopandas, rasterio, shapely, requests, pyyaml, matplotlib, seaborn, joblib, openpyxl, and pyarrow. Add pytest and coverage tooling to `requirements-dev.txt`. Pin exact versions after compatibility testing. In `tests/conftest.py`, define deterministic `fitted_pipeline` and `sample_features` fixtures using a small three class Logistic Regression pipeline; later application tasks extend this file with model bundle fixtures.

- [ ] **Step 4: Run the test suite for the contract**

Run: `python -m pytest tests/test_config.py -v`  
Expected: PASS.

- [ ] **Step 5: Commit the project contract**

```bash
git add pyproject.toml requirements.txt requirements-dev.txt config/project.yaml src/maize_yield tests/conftest.py tests/test_config.py
git commit -m "build: establish maize modelling project contract"
```

### Task 2: Add Provenance and Immutable Download Handling

**Files:**
- Create: `config/sources.yaml`
- Create: `src/maize_yield/provenance.py`
- Create: `scripts/download_public_data.py`
- Create: `data/README.md`
- Create: `tests/test_provenance.py`

**Interfaces:**
- Consumes: `ProjectConfig`
- Produces: `SourceRecord`, `sha256_file(path: Path) -> str`, `download_source(record: SourceRecord, raw_dir: Path) -> Path`, and `write_source_manifest(records: Sequence[SourceRecord], path: Path) -> None`

- [ ] **Step 1: Write failing checksum and immutability tests**

```python
from pathlib import Path

import pytest

from maize_yield.provenance import SourceRecord, sha256_file, write_source_manifest


def test_sha256_and_manifest_are_deterministic(tmp_path: Path):
    source = tmp_path / "sample.bin"
    source.write_bytes(b"maize")
    digest = sha256_file(source)
    assert digest == "d955ca97e44d62bb74b18fafe616cb99eac6386871b5cac69429561838799e5e"
    record = SourceRecord(
        source_id="sample", title="Sample", url="https://example.invalid/sample",
        doi="10.0000/example", licence="CC BY 4.0", retrieved_on="2026-08-27",
        local_path=source, sha256=digest, units="t/ha", spatial_resolution="state",
        temporal_coverage="1999-2023", transformation="none",
    )
    manifest = tmp_path / "manifest.csv"
    write_source_manifest([record], manifest)
    assert "d955ca97" in manifest.read_text(encoding="utf-8")


def test_existing_file_with_wrong_checksum_is_rejected(tmp_path: Path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"wrong")
    record = SourceRecord.minimal("sample", "https://example.invalid", "0" * 64)
    with pytest.raises(ValueError, match="checksum"):
        record.validate_local_file(source)
```

- [ ] **Step 2: Run the provenance tests and verify failure**

Run: `python -m pytest tests/test_provenance.py -v`  
Expected: FAIL because `maize_yield.provenance` does not exist.

- [ ] **Step 3: Implement source records and retrieval safeguards**

Define `SourceRecord` with all manifest columns required by the specification. Download to a temporary sibling file, verify HTTP status, byte count, and configured SHA256, then atomically rename to the final raw path. If a verified final file exists, reuse it. Never overwrite a mismatching file. Configure entries for GROW Africa, its administrative boundaries, four iSDAsoil rasters, and NASA POWER parameter metadata. Keep API requests generated by code because climate output varies by query.

- [ ] **Step 4: Run tests and a manifest dry run**

Run: `python -m pytest tests/test_provenance.py -v`  
Expected: PASS.  
Run: `python scripts/download_public_data.py --manifest-only`  
Expected: creates `data/source_manifest.csv` with all required columns and no raw download.

- [ ] **Step 5: Commit provenance handling**

```bash
git add config/sources.yaml src/maize_yield/provenance.py scripts/download_public_data.py data/README.md tests/test_provenance.py
git commit -m "feat: add reproducible public data provenance"
```

### Task 3: Normalise the GROW Africa Yield Sources

**Files:**
- Create: `src/maize_yield/grow_africa.py`
- Create: `tests/fixtures/grow_africa_sample.csv`
- Create: `tests/test_grow_africa.py`
- Modify: `scripts/build_dataset.py`

**Interfaces:**
- Consumes: downloaded GROW Africa workbooks
- Produces: `load_regional_yield(path: Path) -> pd.DataFrame`, `extract_primary_panel(frame: pd.DataFrame) -> pd.DataFrame`, and `extract_external_records(paths: Sequence[Path]) -> pd.DataFrame`

- [ ] **Step 1: Write tests for filtering, units, completeness, and uniqueness**

```python
import pandas as pd
import pytest

from maize_yield.grow_africa import extract_primary_panel


def test_primary_panel_keeps_only_southwest_maize_and_canonical_columns():
    raw = pd.DataFrame({
        "adm1_name": ["Ogun", "Kano", "Oyo"],
        "crop": ["Maize", "Maize", "Rice"],
        "harvest_year": [2001, 2001, 2001],
        "yield_t_ha": [1.8, 2.2, 2.5],
        "source": ["HarvestStat"] * 3,
        "quality_flag": ["A"] * 3,
    })
    result = extract_primary_panel(raw)
    assert result[["state", "harvest_year", "yield_t_ha"]].to_dict("records") == [
        {"state": "Ogun", "harvest_year": 2001, "yield_t_ha": 1.8}
    ]


def test_duplicate_state_year_is_rejected():
    raw = pd.DataFrame({
        "adm1_name": ["Ekiti", "Ekiti"], "crop": ["Maize", "Maize"],
        "harvest_year": [2000, 2000], "yield_t_ha": [1.1, 1.2],
    })
    with pytest.raises(ValueError, match="duplicate state-year"):
        extract_primary_panel(raw)
```

- [ ] **Step 2: Run tests and confirm the missing loader failure**

Run: `python -m pytest tests/test_grow_africa.py -v`  
Expected: FAIL because `maize_yield.grow_africa` is absent.

- [ ] **Step 3: Implement explicit workbook adapters**

Inspect workbook headers and map them through source specific dictionaries rather than positional column indexes. Canonicalise crop spelling and state names, convert reported yield to tonnes per hectare from documented source units, retain source and quality fields, and reject nonfinite or nonpositive outcomes. Require exactly 150 unique primary rows, six states, and years 1999 through 2023 in the real build. For external records, preserve latitude, longitude, observation year, study identifier, and measurement method; record exclusion reasons in a separate audit table.

- [ ] **Step 4: Verify unit tests and the real panel audit**

Run: `python -m pytest tests/test_grow_africa.py -v`  
Expected: PASS.  
Run: `python scripts/build_dataset.py --stage yield-only --audit`  
Expected: reports 150 primary state year rows and no duplicate state year.

- [ ] **Step 5: Commit source normalisation**

```bash
git add src/maize_yield/grow_africa.py scripts/build_dataset.py tests/fixtures/grow_africa_sample.csv tests/test_grow_africa.py
git commit -m "feat: normalise GROW Africa maize yields"
```

### Task 4: Extract Soil and Climate Features

**Files:**
- Create: `src/maize_yield/spatial_features.py`
- Create: `tests/test_spatial_features.py`
- Modify: `scripts/build_dataset.py`

**Interfaces:**
- Consumes: state polygons, iSDAsoil rasters, NASA POWER responses, and source metadata
- Produces: `inverse_isda_transform(values: np.ndarray, property_name: str) -> np.ndarray`, `summarise_raster_by_polygon(raster_path: Path, polygons: gpd.GeoDataFrame, property_name: str) -> pd.DataFrame`, `aggregate_power_months(frame: pd.DataFrame, months: Sequence[int]) -> pd.DataFrame`, and `extract_point_features(records: pd.DataFrame, ...) -> pd.DataFrame`

- [ ] **Step 1: Write transformation and climate aggregation tests**

```python
import numpy as np
import pandas as pd

from maize_yield.spatial_features import aggregate_power_months, inverse_isda_transform


def test_isda_nutrient_inverse_transform_uses_expm1():
    encoded = np.array([0.0, 10.0])
    decoded = inverse_isda_transform(encoded, "nitrogen")
    np.testing.assert_allclose(decoded, np.expm1(encoded / 10.0))


def test_power_seasonal_aggregation_weights_precipitation_by_days():
    monthly = pd.DataFrame({
        "state": ["Ogun", "Ogun"], "year": [2020, 2020], "month": [4, 5],
        "T2M": [27.0, 29.0], "RH2M": [70.0, 74.0],
        "PRECTOTCORR": [2.0, 3.0], "days_in_month": [30, 31],
    })
    result = aggregate_power_months(monthly, months=[4, 5]).iloc[0]
    assert result["temperature"] == 28.0
    assert result["humidity"] == 72.0
    assert result["rainfall"] == 153.0
```

- [ ] **Step 2: Run the spatial tests and confirm failure**

Run: `python -m pytest tests/test_spatial_features.py -v`  
Expected: FAIL because the spatial module is absent.

- [ ] **Step 3: Implement coordinate, transformation, and zonal rules**

Reproject polygons to each raster coordinate reference system before masking. Exclude raster nodata values. Apply `expm1(value / 10)` to nitrogen, phosphorus, and potassium, and the verified iSDAsoil pH conversion from its metadata. Return median, interquartile range, and valid pixel count for each state. For POWER, retain raw monthly values, multiply precipitation rate by days in month, calculate state means across intersecting grid cells, and aggregate the configured season. Record nearest cell fallbacks. Use the same transforms at point coordinates for external data.

- [ ] **Step 4: Run unit tests and validate physical ranges on real extracts**

Run: `python -m pytest tests/test_spatial_features.py -v`  
Expected: PASS.  
Run: `python scripts/build_dataset.py --stage features-only --audit`  
Expected: six state soil summaries, 150 state year climate rows, no negative rainfall, humidity from 0 through 100, and finite pH.

- [ ] **Step 5: Commit spatial feature extraction**

```bash
git add src/maize_yield/spatial_features.py scripts/build_dataset.py tests/test_spatial_features.py
git commit -m "feat: extract public soil and climate features"
```

### Task 5: Build the Analytical Panel and Leakage Safe Target

**Files:**
- Create: `src/maize_yield/dataset.py`
- Create: `src/maize_yield/splits.py`
- Create: `tests/fixtures/analytical_sample.csv`
- Create: `tests/test_dataset.py`
- Create: `tests/test_splits.py`
- Modify: `scripts/build_dataset.py`

**Interfaces:**
- Consumes: canonical yield, soil, and climate tables
- Produces: `build_state_year_panel(yield_df, soil_df, climate_df) -> pd.DataFrame`, `partition_primary_panel(frame, test_years) -> tuple[pd.DataFrame, pd.DataFrame]`, `fit_yield_thresholds(y_train: pd.Series) -> YieldThresholds`, and `apply_yield_classes(y: pd.Series, thresholds: YieldThresholds) -> pd.Categorical`

- [ ] **Step 1: Write join cardinality and train only threshold tests**

```python
import pandas as pd

from maize_yield.splits import apply_yield_classes, fit_yield_thresholds, partition_primary_panel


def test_partition_is_grouped_by_year_and_has_no_overlap():
    frame = pd.DataFrame({
        "state": ["Ekiti", "Ogun"] * 6,
        "harvest_year": [1999, 1999, 2000, 2000, 2004, 2004, 2005, 2005, 2009, 2009, 2010, 2010],
        "yield_t_ha": range(12),
    })
    train, test = partition_primary_panel(frame, (1999, 2004, 2009))
    assert set(train.harvest_year).isdisjoint(set(test.harvest_year))
    assert set(test.harvest_year) == {1999, 2004, 2009}


def test_test_outcome_cannot_change_training_thresholds():
    train_y = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    thresholds = fit_yield_thresholds(train_y)
    labels_a = apply_yield_classes(pd.Series([0.1, 100.0]), thresholds)
    labels_b = apply_yield_classes(pd.Series([0.2, 1000.0]), thresholds)
    assert thresholds.low_upper == train_y.quantile(0.33)
    assert thresholds.moderate_upper == train_y.quantile(0.66)
    assert labels_a.tolist() == labels_b.tolist()
```

- [ ] **Step 2: Run focused tests and verify failure**

Run: `python -m pytest tests/test_dataset.py tests/test_splits.py -v`  
Expected: FAIL because dataset and split modules are absent.

- [ ] **Step 3: Implement validated one to one joins and immutable thresholds**

Use pandas merge validation to require one to one state year climate joins and many to one state soil joins. Fail with a report when a required core feature is entirely missing, a state year is duplicated, or a yield row is dropped unexpectedly. Preserve observed missing values for pipeline imputation. Define ordered labels `Low`, `Moderate`, `High` and serialisable threshold metadata. Export split labels without exporting transformed test predictors.

- [ ] **Step 4: Build and audit the real panel**

Run: `python -m pytest tests/test_dataset.py tests/test_splits.py -v`  
Expected: PASS.  
Run: `python scripts/build_dataset.py --write`  
Expected: writes `data/processed/southwest_maize_state_year.csv` with 150 rows, seven core predictors, outcome, state, year, source fields, and primary split; reports 120 development and 30 test observations.

- [ ] **Step 5: Commit the analytical dataset**

```bash
git add src/maize_yield/dataset.py src/maize_yield/splits.py scripts/build_dataset.py tests/fixtures/analytical_sample.csv tests/test_dataset.py tests/test_splits.py data/processed/southwest_maize_state_year.csv
git commit -m "feat: build leakage safe state year panel"
```

### Task 6: Create Preprocessing Pipelines and Missingness Audit

**Files:**
- Create: `src/maize_yield/preprocessing.py`
- Create: `tests/test_preprocessing.py`

**Interfaces:**
- Consumes: core or extended feature frames
- Produces: `build_preprocessor(specification: Literal["core", "extended"], scale_numeric: bool) -> ColumnTransformer`, `missingness_table(frame: pd.DataFrame) -> pd.DataFrame`, and `physical_range_flags(frame: pd.DataFrame) -> pd.DataFrame`

- [ ] **Step 1: Write tests for imputation, scaling, state encoding, and unseen categories**

```python
import pandas as pd

from maize_yield.preprocessing import build_preprocessor


def test_extended_preprocessor_handles_missing_and_unseen_state():
    train = pd.DataFrame({
        "nitrogen": [1.0, None], "phosphorus": [2.0, 4.0], "potassium": [3.0, 5.0],
        "temperature": [27.0, 28.0], "humidity": [70.0, 75.0], "soil_ph": [6.0, 6.5],
        "rainfall": [900.0, 1000.0], "state": ["Ogun", "Oyo"],
    })
    test = train.iloc[[0]].assign(state="Ekiti", nitrogen=None)
    transformed = build_preprocessor("extended", scale_numeric=True).fit(train).transform(test)
    assert transformed.shape[0] == 1
    assert not pd.isna(transformed).any()
```

- [ ] **Step 2: Run preprocessing tests and verify failure**

Run: `python -m pytest tests/test_preprocessing.py -v`  
Expected: FAIL because the preprocessing module is absent.

- [ ] **Step 3: Implement family aware transformations**

Use `SimpleImputer(strategy="median", add_indicator=True)` for numeric columns. Apply `StandardScaler` only when requested by Logistic Regression or SVM. Use `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` for state in the extended model. Define physical checks: humidity 0 to 100, rainfall at least 0, temperature from 10 to 45 degrees Celsius, soil pH from 3 to 10, and nutrients at least 0. Flag out of range values without clipping them.

- [ ] **Step 4: Run tests and inspect feature names**

Run: `python -m pytest tests/test_preprocessing.py -v`  
Expected: PASS and transformed feature names are stable across repeated fits.

- [ ] **Step 5: Commit preprocessing**

```bash
git add src/maize_yield/preprocessing.py tests/test_preprocessing.py
git commit -m "feat: add leakage safe preprocessing pipelines"
```

### Task 7: Generate Reproducible Exploratory Analysis

**Files:**
- Create: `src/maize_yield/eda.py`
- Create: `scripts/run_eda.py`
- Create: `tests/test_eda.py`

**Interfaces:**
- Consumes: processed panel with split indicator
- Produces: `generate_eda_tables(frame: pd.DataFrame, output_dir: Path) -> list[Path]`, `generate_eda_figures(frame: pd.DataFrame, output_dir: Path) -> list[Path]`, and `write_eda_manifest(paths: Sequence[Path], manifest_path: Path) -> None`

- [ ] **Step 1: Write tests for exact EDA outputs**

```python
from pathlib import Path

import pandas as pd

from maize_yield.eda import generate_eda_tables


def test_eda_tables_include_objective_two_evidence(tmp_path: Path):
    frame = pd.read_csv("tests/fixtures/analytical_sample.csv")
    paths = generate_eda_tables(frame, tmp_path)
    names = {path.name for path in paths}
    assert {"descriptive_statistics.csv", "missingness.csv", "class_counts.csv", "state_year_counts.csv"} <= names
```

- [ ] **Step 2: Run the EDA test and confirm failure**

Run: `python -m pytest tests/test_eda.py -v`  
Expected: FAIL because the EDA module is absent.

- [ ] **Step 3: Implement publication quality tables and figures**

Export descriptive statistics, missingness, class counts, state and year coverage, Pearson and Spearman correlations, and development versus test summaries. Generate yield and predictor distributions, feature by class plots, state trends, annual climate trends, correlation heat maps, split comparison plots, and an analytical sample flow. Use units in labels, a colour blind safe palette, 300 dpi PNG output, and a CSV figure manifest containing filename, title, purpose, and source columns.

- [ ] **Step 4: Run EDA tests and the real generation command**

Run: `python -m pytest tests/test_eda.py -v`  
Expected: PASS.  
Run: `python scripts/run_eda.py --input data/processed/southwest_maize_state_year.csv --output results`  
Expected: all Objective Two table and figure files exist and open without warnings.

- [ ] **Step 5: Commit EDA outputs and code**

```bash
git add src/maize_yield/eda.py scripts/run_eda.py tests/test_eda.py results/tables results/figures
git commit -m "feat: generate objective aligned exploratory analysis"
```

### Task 8: Register the Five Models and Search Spaces

**Files:**
- Create: `src/maize_yield/models.py`
- Create: `tests/test_models.py`

**Interfaces:**
- Consumes: preprocessing factory and random seed
- Produces: `ModelSpec`, `model_registry(seed: int, specification: str) -> dict[str, ModelSpec]`, and `build_pipeline(model_spec: ModelSpec, specification: str) -> Pipeline`

- [ ] **Step 1: Write model registry tests**

```python
from maize_yield.models import model_registry


def test_registry_contains_all_requested_classifiers():
    registry = model_registry(seed=20260827, specification="core")
    assert set(registry) == {
        "logistic_regression", "decision_tree", "random_forest", "svm", "xgboost"
    }
    assert all(spec.param_distributions for spec in registry.values())


def test_probability_interface_is_available_for_every_model():
    registry = model_registry(seed=20260827, specification="core")
    assert all(hasattr(spec.estimator, "predict_proba") for spec in registry.values())
```

- [ ] **Step 2: Run registry tests and verify failure**

Run: `python -m pytest tests/test_models.py -v`  
Expected: FAIL because the model registry is absent.

- [ ] **Step 3: Implement estimators and bounded search spaces**

Configure multinomial Logistic Regression, CART Decision Tree, Random Forest, probability enabled SVM, and multiclass XGBoost. Include fixed random state where supported and use single threaded estimators inside an outer parallel search to avoid CPU oversubscription. Define explicit search values for regularisation, tree depth, leaf size, forest size, SVM kernel parameters, XGBoost learning rate, sampling, and regularisation. Include `class_weight` options only where the estimator supports them.

- [ ] **Step 4: Run model registry tests**

Run: `python -m pytest tests/test_models.py -v`  
Expected: PASS with no deprecation warnings.

- [ ] **Step 5: Commit the model registry**

```bash
git add src/maize_yield/models.py tests/test_models.py
git commit -m "feat: register requested maize yield classifiers"
```

### Task 9: Implement Grouped Tuning and the Selection Rule

**Files:**
- Create: `src/maize_yield/training.py`
- Create: `scripts/train_models.py`
- Create: `tests/test_training.py`

**Interfaces:**
- Consumes: model registry, development features, class labels, and harvest year groups
- Produces: `make_grouped_cv(y, groups, folds, seed) -> StratifiedGroupKFold`, `tune_model(spec, X, y, groups, cv, seed) -> SearchResult`, `select_best_model(results: Sequence[SearchResult]) -> SearchResult`, and `train_all_models(...) -> TrainingBundle`. `SearchResult` is a frozen dataclass with `model_name`, `mean_f1_macro`, `mean_roc_auc`, `standard_error_f1`, `complexity_rank`, `best_params`, and `fitted_pipeline`.

- [ ] **Step 1: Write leakage and selection rule tests**

```python
import numpy as np

from maize_yield.training import SearchResult, make_grouped_cv, select_best_model


def test_grouped_cv_never_splits_one_year_across_train_and_validation():
    y = np.array([0, 1, 2] * 10)
    groups = np.repeat(np.arange(10), 3)
    cv = make_grouped_cv(y, groups, folds=5, seed=20260827)
    for train_idx, valid_idx in cv.split(np.zeros((30, 1)), y, groups):
        assert set(groups[train_idx]).isdisjoint(set(groups[valid_idx]))


def test_selection_uses_macro_f1_then_auc_then_variability_then_simplicity():
    results = [
        SearchResult("random_forest", 0.70, 0.80, 0.04, 4, {}, None),
        SearchResult("logistic_regression", 0.70, 0.80, 0.04, 1, {}, None),
        SearchResult("svm", 0.69, 0.90, 0.02, 3, {}, None),
    ]
    assert select_best_model(results).model_name == "logistic_regression"
```

- [ ] **Step 2: Run training tests and confirm failure**

Run: `python -m pytest tests/test_training.py -v`  
Expected: FAIL because grouped training is absent.

- [ ] **Step 3: Implement grouped RandomizedSearchCV and result capture**

Use scoring keys `f1_macro`, `roc_auc_ovr_weighted`, `precision_macro`, and `recall_macro`, with `refit="f1_macro"`. Pass harvest year groups to every split. Persist each candidate parameter set, fold scores, ranks, runtime, fitted pipeline, feature specification, threshold values, and software versions. Implement the approved one standard error tie handling before AUC, variability, and model simplicity tie breakers.

- [ ] **Step 4: Run synthetic and real development training**

Run: `python -m pytest tests/test_training.py -v`  
Expected: PASS.  
Run: `python scripts/train_models.py --config config/project.yaml`  
Expected: five requested models complete for core and extended specifications, soil and climate ablations complete, and no primary test metric is printed or written during tuning.

- [ ] **Step 5: Commit grouped training**

```bash
git add src/maize_yield/training.py scripts/train_models.py tests/test_training.py results/metrics/cross_validation.csv results/tables/hyperparameters.csv
git commit -m "feat: tune models with grouped cross validation"
```

### Task 10: Evaluate the Untouched Test, Temporal Stress, and External Data

**Files:**
- Create: `src/maize_yield/evaluation.py`
- Create: `scripts/evaluate_models.py`
- Create: `tests/test_evaluation.py`

**Interfaces:**
- Consumes: selected training result, independent test data, temporal stress data, and eligible external records
- Produces: `classification_metrics(y_true, y_pred, probabilities, classes) -> dict[str, float]`, `cluster_bootstrap_indices(clusters: np.ndarray, n_boot: int, seed: int) -> Iterator[np.ndarray]`, `cluster_bootstrap_metrics(..., cluster, n_boot=2000, seed=20260827) -> pd.DataFrame`, `plot_multiclass_curves(...) -> list[Path]`, and `evaluate_selected_model(...) -> EvaluationBundle`

- [ ] **Step 1: Write exact multiclass metric and clustered bootstrap tests**

```python
import numpy as np

from maize_yield.evaluation import classification_metrics, cluster_bootstrap_indices


def test_classification_metrics_include_requested_outputs():
    y_true = np.array(["Low", "Moderate", "High", "High"])
    y_pred = np.array(["Low", "High", "High", "Moderate"])
    proba = np.array([[.8,.1,.1],[.1,.3,.6],[.1,.1,.8],[.1,.6,.3]])
    metrics = classification_metrics(y_true, y_pred, proba, ["Low", "Moderate", "High"])
    assert {"precision_macro", "recall_macro", "f1_macro", "roc_auc_ovr_macro", "average_precision_macro"} <= metrics


def test_cluster_bootstrap_keeps_year_rows_together():
    clusters = np.array([2000, 2000, 2001, 2001, 2002, 2002])
    for indices in cluster_bootstrap_indices(clusters, n_boot=20, seed=20260827):
        for year in np.unique(clusters[indices]):
            assert np.sum(clusters[indices] == year) % 2 == 0
```

- [ ] **Step 2: Run evaluation tests and verify failure**

Run: `python -m pytest tests/test_evaluation.py -v`  
Expected: FAIL because the evaluation module is absent.

- [ ] **Step 3: Implement all approved evaluation outputs**

Calculate accuracy, balanced accuracy, per class, macro, and weighted precision, recall, and F1; one versus rest ROC AUC; average precision; log loss; Brier score; count and row percentage confusion matrices. Use 2,000 year clustered bootstrap replicates and percentile confidence intervals. Mark a metric `not_estimable` with its reason when a test subset lacks a required class. Generate ROC, precision recall, calibration, confusion matrix, permutation importance, partial dependence, and comparison figures. Run the separate 1999 through 2019 fit and 2020 through 2023 temporal test without reusing the primary test fitted model. Apply frozen primary thresholds to eligible external outcomes and clearly label source heterogeneity.

- [ ] **Step 4: Run the independent evaluation exactly once**

Run: `python -m pytest tests/test_evaluation.py -v`  
Expected: PASS.  
Run: `python scripts/evaluate_models.py --selected results/metrics/selected_model.json --write`  
Expected: test, temporal, sensitivity, and external outputs are written with per class support and confidence intervals; figures contain all three labels where estimable.

- [ ] **Step 5: Commit evaluation evidence**

```bash
git add src/maize_yield/evaluation.py scripts/evaluate_models.py tests/test_evaluation.py results/metrics results/tables results/figures
git commit -m "feat: evaluate selected model with uncertainty"
```

### Task 11: Freeze the Deployable Artifact and Rebuild Entry Point

**Files:**
- Create: `src/maize_yield/artifacts.py`
- Create: `scripts/build_all.py`
- Create: `tests/test_rebuild.py`
- Create: `models/best_pipeline.joblib`
- Create: `models/model_metadata.json`
- Modify: `requirements.txt`

**Interfaces:**
- Consumes: selected final pipeline and generated outputs
- Produces: `save_model_bundle(pipeline, metadata, model_dir) -> ModelBundlePaths`, `load_model_bundle(model_dir) -> tuple[Pipeline, dict]`, and a single `python scripts/build_all.py` rebuild command

- [ ] **Step 1: Write parity and clean rebuild tests**

```python
from pathlib import Path

import numpy as np

from maize_yield.artifacts import load_model_bundle, save_model_bundle


def test_saved_model_predictions_match_memory_model(tmp_path: Path, fitted_pipeline, sample_features):
    before = fitted_pipeline.predict_proba(sample_features)
    save_model_bundle(fitted_pipeline, {"schema_version": "1.0.0"}, tmp_path)
    loaded, metadata = load_model_bundle(tmp_path)
    np.testing.assert_allclose(before, loaded.predict_proba(sample_features))
    assert metadata["schema_version"] == "1.0.0"
```

- [ ] **Step 2: Run artifact tests and verify failure**

Run: `python -m pytest tests/test_rebuild.py -v`  
Expected: FAIL because artifact serialisation is absent.

- [ ] **Step 3: Implement checksummed model bundles and orchestration**

Save the fitted pipeline with Joblib and JSON metadata containing feature order, feature specification, ordered class labels, numeric class thresholds, expected units and ranges, training coverage, source manifest hash, code commit, dependency versions, model checksum, selection metric, and intended use statement. Verify checksum and schema version during load. Make `build_all.py` run source verification, data build, EDA, tuning, independent evaluation, and artifact save in order, with `--from-processed` for reproducibility without network access.

- [ ] **Step 4: Verify the full empirical build**

Run: `python -m pytest -q`  
Expected: all tests pass.  
Run: `python scripts/build_all.py --from-processed`  
Expected: exits 0 and reproduces model metadata, metric files, tables, and figures.  
Run: `git diff --exit-code models results data/processed` after a second identical build.  
Expected: exits 0, proving deterministic tracked artifacts.

- [ ] **Step 5: Pin tested dependencies and commit the reproducible build**

```bash
git add src/maize_yield/artifacts.py scripts/build_all.py tests/test_rebuild.py models requirements.txt data/source_manifest.csv data/processed results
git commit -m "feat: freeze reproducible maize yield model bundle"
```

## Plan Coverage Check

| Specification requirement | Implementing task |
|---|---|
| Public provenance and immutable raw data | Tasks 2 through 4 |
| Seven required predictors and six states | Tasks 1, 3 through 5 |
| Missing values, normalisation, and encoding | Task 6 |
| Objective aligned EDA | Task 7 |
| Five requested algorithms | Task 8 |
| Grouped cross validation and leakage controls | Tasks 5, 6, and 9 |
| Precision, recall, F1, ROC AUC, and precision recall | Task 10 |
| Independent, temporal, and external validation | Task 10 |
| Reproducible results and deployable model | Task 11 |
