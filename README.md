# Machine Learning Based Maize Yield Classification in Southwestern Nigeria

The selected model is an extended Random Forest. The following independent test results were produced by the pipeline fitted on the 120 development observations:

| Measure | Value |
| --- | ---: |
| Accuracy | 0.667 |
| Macro precision | 0.672 |
| Macro recall | 0.671 |
| Macro F1 | 0.663 |
| Macro one versus rest ROC AUC | 0.713 |
| Macro average precision | 0.638 |


The climate fields are complete April through October summaries. Application outputs are therefore retrospective end of season classifications, not early season forecasts.

## Run on Windows

1. Extract the ZIP and open the `maize_yield_prediction` folder in VS Code.
2. Open a PowerShell terminal in that folder.
3. Create and activate an environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

4. Run the tests:

```powershell
python -m pytest -q
```

5. Start the application:

```powershell
python -m streamlit run app.py
```

6. Open the local address shown in the terminal, normally `http://localhost:8501`.

## Run on macOS or Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m streamlit run app.py
```

## Inputs and units

| Column | Meaning | Unit |
| --- | --- | --- |
| `nitrogen` | iSDAsoil total topsoil nitrogen | g/kg |
| `phosphorus` | iSDAsoil extractable topsoil phosphorus | ppm |
| `potassium` | iSDAsoil extractable topsoil potassium | ppm |
| `temperature` | April through October mean air temperature | degrees Celsius |
| `humidity` | April through October mean relative humidity | percent |
| `soil_ph` | Topsoil pH | pH units |
| `rainfall` | April through October precipitation total | mm |
| `state` | Southwestern Nigerian state | category |


To recreate the processed data from the original public sources, run:

```bash
python scripts/download_public_data.py
python scripts/build_dataset.py --refresh-soil
python scripts/run_eda.py
python scripts/train_and_evaluate.py
```

The GROW Africa archive is checksum verified before use. iSDAsoil extraction reads public Cloud Optimized GeoTIFF overviews and can take several minutes. Source titles, DOI values, licences, retrieval dates, units, transformations, and local checksums are recorded in `data/source_manifest.csv`.


