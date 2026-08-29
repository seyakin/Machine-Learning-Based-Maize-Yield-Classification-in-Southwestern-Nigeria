# Maize Yield Streamlit Application Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and package an offline Streamlit application that makes validated single and batch maize yield class predictions from the frozen research model.

**Architecture:** A framework independent inference layer owns schema validation, model loading, warnings, and prediction formatting. Streamlit is a thin presentation layer over that interface, while the release packager includes only required code, processed data, model artifacts, results, tests, and VS Code instructions.

**Tech Stack:** Python 3.11, Streamlit, pandas, NumPy, scikit learn, Joblib, Pydantic, Plotly, Pytest

**Spec:** `docs/superpowers/specs/2026-08-27-maize-yield-phd-thesis-and-app-design.md`

## Global Constraints

- Load the checksummed `models/best_pipeline.joblib` and `models/model_metadata.json` created by the data and model plan.
- Accept the seven core predictor units recorded in model metadata and state only when the deployed feature specification requires it.
- Return Low, Moderate, or High plus all class probabilities and the frozen class cut points.
- Reject nonnumeric, missing, nonfinite, and physically impossible values; warn on plausible values outside the training range.
- Do not require network access at runtime.
- Show units, limitations, model version, intended use, and a decision support disclaimer.
- Support accessible single prediction and validated batch CSV workflows.
- Package a clean ZIP that runs in VS Code on Windows and other common desktop platforms.

## File Structure

```text
├── app.py
├── .streamlit/config.toml
├── .vscode/settings.json
├── src/maize_yield/
│   ├── schema.py             # typed input contract
│   └── inference.py          # framework independent prediction service
├── data/templates/
│   └── batch_prediction_template.csv
├── tests/
│   ├── conftest.py
│   ├── test_schema.py
│   ├── test_inference.py
│   ├── test_batch_prediction.py
│   └── test_app_smoke.py
├── scripts/
│   └── package_release.py
└── README.md
```

---

### Task 1: Define the Prediction Input and Output Contract

**Files:**
- Create: `tests/conftest.py`
- Create: `src/maize_yield/schema.py`
- Create: `tests/test_schema.py`
- Modify: `requirements.txt`

**Interfaces:**
- Consumes: model metadata fields `feature_order`, `units`, `physical_ranges`, `training_ranges`, and `feature_specification`
- Produces: `PredictionInput`, `ValidationIssue`, `validate_prediction_frame(frame: pd.DataFrame, metadata: dict) -> ValidationReport`

- [ ] **Step 1: Write failing schema tests**

```python
import pandas as pd

from maize_yield.schema import validate_prediction_frame


def test_valid_single_record_passes(model_metadata):
    frame = pd.DataFrame([{
        "nitrogen": 1.2, "phosphorus": 12.0, "potassium": 85.0,
        "temperature": 27.5, "humidity": 74.0, "soil_ph": 6.2,
        "rainfall": 980.0,
    }])
    report = validate_prediction_frame(frame, model_metadata)
    assert report.errors == []


def test_impossible_values_are_errors_and_extrapolation_is_a_warning(model_metadata, valid_frame):
    frame = valid_frame.assign(humidity=120.0, rainfall=4000.0)
    report = validate_prediction_frame(frame, model_metadata)
    assert any(issue.field == "humidity" for issue in report.errors)
    assert any(issue.field == "rainfall" for issue in report.warnings)
```

In `tests/conftest.py`, define `model_metadata`, `valid_frame`, `valid_csv_bytes`, `model_bundle_dir`, `corrupt_model_bundle_dir`, `service`, and `project_root` fixtures. Build model bundle fixtures with a three class fitted scikit learn pipeline so tests do not depend on the production artifact. Add Streamlit, Pydantic, and Plotly to `requirements.txt` at their compatibility tested versions.

- [ ] **Step 2: Run schema tests and verify failure**

Run: `python -m pytest tests/test_schema.py -v`  
Expected: FAIL because the schema module is absent.

- [ ] **Step 3: Implement typed validation with row level issues**

Validate required columns in model feature order, coerce only unambiguous numeric strings, reject booleans and infinity, apply physical ranges, and compare valid values with training minima and maxima. Return errors and warnings carrying row number, field, supplied value, and a plain language message. Require state only when metadata says `extended`; accept only the six Southwestern state names.

- [ ] **Step 4: Run schema tests**

Run: `python -m pytest tests/test_schema.py -v`  
Expected: PASS.

- [ ] **Step 5: Commit the prediction schema**

```bash
git add src/maize_yield/schema.py tests/conftest.py tests/test_schema.py requirements.txt
git commit -m "feat: define validated prediction schema"
```

### Task 2: Implement Framework Independent Inference

**Files:**
- Create: `src/maize_yield/inference.py`
- Create: `tests/test_inference.py`

**Interfaces:**
- Consumes: `load_model_bundle`, `validate_prediction_frame`, and a valid pandas frame
- Produces: `PredictionService.from_directory(path: Path) -> PredictionService`, `PredictionService.predict(frame: pd.DataFrame) -> PredictionResult`, and `PredictionResult.to_frame() -> pd.DataFrame`

- [ ] **Step 1: Write model loading and probability tests**

```python
import numpy as np
import pytest

from maize_yield.inference import PredictionService


def test_prediction_returns_ordered_classes_and_probabilities(model_bundle_dir, valid_frame):
    service = PredictionService.from_directory(model_bundle_dir)
    result = service.predict(valid_frame)
    assert result.labels[0] in {"Low", "Moderate", "High"}
    assert result.probabilities.columns.tolist() == ["Low", "Moderate", "High"]
    np.testing.assert_allclose(result.probabilities.sum(axis=1), 1.0)


def test_corrupt_model_checksum_is_rejected(corrupt_model_bundle_dir):
    with pytest.raises(ValueError, match="checksum"):
        PredictionService.from_directory(corrupt_model_bundle_dir)
```

- [ ] **Step 2: Run inference tests and verify failure**

Run: `python -m pytest tests/test_inference.py -v`  
Expected: FAIL because the inference service is absent.

- [ ] **Step 3: Implement stable prediction formatting**

Verify schema version and model checksum during service construction. Select columns in stored order, validate them, call `predict_proba`, map estimator class order to the fixed Low, Moderate, High order, and choose the maximum probability class. Return class thresholds, warnings, model name, version, training coverage, and a low confidence flag when the highest probability is below the calibrated threshold stored in metadata.

- [ ] **Step 4: Run inference tests**

Run: `python -m pytest tests/test_inference.py -v`  
Expected: PASS and loaded predictions match the training artifact parity fixture.

- [ ] **Step 5: Commit inference**

```bash
git add src/maize_yield/inference.py tests/test_inference.py
git commit -m "feat: add checksummed maize yield inference service"
```

### Task 3: Build the Accessible Single Prediction Interface

**Files:**
- Create: `app.py`
- Create: `.streamlit/config.toml`
- Create: `tests/test_app_smoke.py`

**Interfaces:**
- Consumes: `PredictionService`
- Produces: `render_single_prediction(service: PredictionService) -> None` and the `streamlit run app.py` entry point

- [ ] **Step 1: Write a Streamlit import and service wiring smoke test**

```python
from pathlib import Path


def test_app_imports_and_model_paths_exist():
    import app
    assert Path(app.MODEL_DIR, "best_pipeline.joblib").exists()
    assert Path(app.MODEL_DIR, "model_metadata.json").exists()
    assert callable(app.main)
```

- [ ] **Step 2: Run the smoke test and verify failure**

Run: `python -m pytest tests/test_app_smoke.py -v`  
Expected: FAIL because `app.py` is absent.

- [ ] **Step 3: Implement the single record page**

Use a page title `Southwestern Nigeria Maize Yield Classifier`. Display a short study scope statement, seven labelled numeric controls with units and metadata derived bounds, and state only for an extended model. On submission, show the predicted class as text, a three class probability bar chart with text labels, the exact Low and Moderate cut points in tonnes per hectare, extrapolation warnings, model version, training years, and the decision support disclaimer. Cache only the immutable model service. Catch validation errors and model loading errors with actionable messages and no stack trace.

- [ ] **Step 4: Verify the page starts and responds**

Run: `python -m pytest tests/test_app_smoke.py -v`  
Expected: PASS.  
Run: `streamlit run app.py --server.headless true --server.port 8501`  
Expected: health endpoint returns HTTP 200 and the page loads without a Python exception.

- [ ] **Step 5: Commit the single prediction interface**

```bash
git add app.py .streamlit/config.toml tests/test_app_smoke.py
git commit -m "feat: build accessible Streamlit prediction page"
```

### Task 4: Add Validated Batch Prediction

**Files:**
- Create: `data/templates/batch_prediction_template.csv`
- Create: `tests/test_batch_prediction.py`
- Modify: `app.py`
- Modify: `src/maize_yield/inference.py`

**Interfaces:**
- Consumes: uploaded CSV bytes and `PredictionService`
- Produces: `read_batch_csv(payload: bytes, metadata: dict, max_rows: int = 10000) -> pd.DataFrame` and downloadable prediction CSV

- [ ] **Step 1: Write batch validation tests**

```python
import pytest

from maize_yield.inference import read_batch_csv


def test_batch_preserves_rows_and_adds_prediction_columns(valid_csv_bytes, service):
    frame = read_batch_csv(valid_csv_bytes, service.metadata)
    output = service.predict(frame).to_frame()
    assert len(output) == len(frame)
    assert {"predicted_class", "probability_low", "probability_moderate", "probability_high"} <= set(output)


def test_batch_rejects_duplicate_columns_and_excess_rows(service):
    with pytest.raises(ValueError, match="duplicate"):
        read_batch_csv(csv_with_duplicate_header(), service.metadata)
    with pytest.raises(ValueError, match="10,000"):
        read_batch_csv(csv_with_rows(10001), service.metadata)
```

- [ ] **Step 2: Run batch tests and confirm failure**

Run: `python -m pytest tests/test_batch_prediction.py -v`  
Expected: FAIL because batch loading is absent.

- [ ] **Step 3: Implement bounded batch upload and export**

Accept UTF 8 CSV up to 5 MB and 10,000 rows. Reject empty files, duplicate headers, missing required columns, invalid encodings, malformed delimiters, and row level physical errors. Present warnings in a downloadable validation report. Preserve original columns, add ordered prediction and probability columns, model version, and warning status, then provide the result through `st.download_button`. Include an exact one row template with documented units.

- [ ] **Step 4: Run batch and full application tests**

Run: `python -m pytest tests/test_batch_prediction.py tests/test_app_smoke.py -v`  
Expected: PASS.

- [ ] **Step 5: Commit batch prediction**

```bash
git add app.py src/maize_yield/inference.py data/templates/batch_prediction_template.csv tests/test_batch_prediction.py
git commit -m "feat: add validated batch maize predictions"
```

### Task 5: Document VS Code Setup and Package the Code Release

**Files:**
- Create: `.vscode/settings.json`
- Create: `README.md`
- Create: `scripts/package_release.py`
- Create: `tests/test_release_package.py`

**Interfaces:**
- Consumes: verified repository files and tracked release allowlist
- Produces: `build_release_zip(project_root: Path, output_path: Path) -> Path` and `dist/maize_yield_prediction_v1.0.0.zip`

- [ ] **Step 1: Write release allowlist and secret exclusion tests**

```python
import zipfile

from scripts.package_release import build_release_zip


def test_release_zip_contains_runtime_and_excludes_transient_files(tmp_path, project_root):
    archive = build_release_zip(project_root, tmp_path / "release.zip")
    with zipfile.ZipFile(archive) as zf:
        names = set(zf.namelist())
    assert "maize_yield_prediction/app.py" in names
    assert "maize_yield_prediction/models/best_pipeline.joblib" in names
    assert "maize_yield_prediction/README.md" in names
    assert not any(".git/" in name or "__pycache__" in name or ".env" in name for name in names)
```

- [ ] **Step 2: Run packaging test and verify failure**

Run: `python -m pytest tests/test_release_package.py -v`  
Expected: FAIL because the packager is absent.

- [ ] **Step 3: Write exact local setup and deterministic packaging**

Document Windows PowerShell commands `py -3.11 -m venv .venv`, `.\.venv\Scripts\Activate.ps1`, `python -m pip install -r requirements.txt`, `python -m pytest -q`, and `streamlit run app.py`. Add equivalent POSIX commands. Explain single and batch fields, units, output interpretation, data provenance, reproduction with `python scripts/build_all.py --from-processed`, limitations, and troubleshooting for interpreter selection and Streamlit ports. Package a fixed allowlist with normalised timestamps and paths under one `maize_yield_prediction/` root. Scan text files for common credential patterns and reject the archive if any are found.

- [ ] **Step 4: Verify the archive in a clean temporary environment**

Run: `python -m pytest tests/test_release_package.py -v`  
Expected: PASS.  
Run: `python scripts/package_release.py --output dist/maize_yield_prediction_v1.0.0.zip`  
Expected: archive contains code, processed data, model, results, figures, tests, requirements, and README, with no raw large datasets or caches.  
Extract to a fresh temporary directory, create a virtual environment, install `requirements.txt`, run `python -m pytest -q`, and start Streamlit headlessly.  
Expected: tests pass and Streamlit health endpoint returns HTTP 200.

- [ ] **Step 5: Commit the verified application release**

```bash
git add .vscode/settings.json README.md scripts/package_release.py tests/test_release_package.py dist/maize_yield_prediction_v1.0.0.zip
git commit -m "release: package reproducible maize prediction app"
```

## Plan Coverage Check

| Specification requirement | Implementing task |
|---|---|
| Single prediction with seven inputs | Tasks 1 through 3 |
| Three classes and probabilities | Task 2 |
| Input ranges, errors, and warnings | Tasks 1, 3, and 4 |
| Batch CSV | Task 4 |
| Offline checksummed model | Task 2 |
| Accessible interface and disclaimer | Task 3 |
| Tests and VS Code instructions | Task 5 |
| Clean distributable ZIP | Task 5 |
