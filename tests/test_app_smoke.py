from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_app_imports_and_model_paths_exist():
    import app

    assert Path(app.MODEL_DIR, "maize_yield_classifier.joblib").exists()
    assert Path(app.MODEL_DIR, "model_metadata.json").exists()
    assert callable(app.main)


def test_streamlit_page_executes_without_uncaught_exception():
    application = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run(timeout=30)
    assert not application.exception
    assert application.title[0].value == "Southwestern Nigeria Maize Yield Classifier"


def test_streamlit_page_discloses_retrospective_inputs_and_post_evaluation_refit():
    application = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run(timeout=30)
    warning_text = " ".join(element.value for element in application.warning).casefold()

    assert "retrospective" in warning_text
    assert "refit" in warning_text
    assert "independent test metrics" in warning_text
