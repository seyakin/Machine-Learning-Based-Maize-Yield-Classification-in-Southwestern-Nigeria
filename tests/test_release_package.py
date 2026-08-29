import zipfile
from pathlib import Path

from scripts.package_release import build_release_zip


def test_release_zip_contains_runtime_and_excludes_transient_files(tmp_path: Path):
    project_root = Path(__file__).resolve().parents[1]
    archive = build_release_zip(project_root, tmp_path / "release.zip")
    with zipfile.ZipFile(archive) as bundle:
        names = set(bundle.namelist())
    assert "maize_yield_prediction/app.py" in names
    assert "maize_yield_prediction/models/maize_yield_classifier.joblib" in names
    assert "maize_yield_prediction/README.md" in names
    assert "maize_yield_prediction/data/processed/southwest_maize_state_year.csv" in names
    assert "maize_yield_prediction/thesis/content/chapter_1.md" in names
    assert "maize_yield_prediction/thesis/evidence/references.csv" in names
    assert "maize_yield_prediction/thesis/scripts/build_thesis.py" in names
    assert "maize_yield_prediction/thesis/assets/figure_3_1_method_workflow.png" in names
    assert "maize_yield_prediction/thesis/output/Maize_Yield_Thesis_Southwestern_Nigeria.docx" in names
    assert "maize_yield_prediction/thesis/output/Maize_Yield_Thesis_Southwestern_Nigeria.pdf" in names
    assert not any(name.endswith("thesis_assets_montage.png") for name in names)
    assert not any(".git/" in name or ".venv/" in name or "__pycache__" in name or ".env" in name for name in names)
    assert not any("GROW-Africa-Database.zip" in name for name in names)
