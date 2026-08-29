"""Streamlit interface for the frozen Southwestern Nigeria maize yield model."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from maize_yield.inference import PredictionService, PredictionValidationError, read_batch_csv

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
TEMPLATE_PATH = ROOT / "data" / "templates" / "batch_prediction_template.csv"

FIELD_LABELS = {
    "nitrogen": "Total nitrogen (g/kg)",
    "phosphorus": "Extractable phosphorus (ppm)",
    "potassium": "Extractable potassium (ppm)",
    "temperature": "April to October mean temperature (degrees Celsius)",
    "humidity": "April to October mean relative humidity (%)",
    "soil_ph": "Topsoil pH",
    "rainfall": "April to October rainfall total (mm)",
}


@st.cache_resource
def load_service() -> PredictionService:
    return PredictionService.from_directory(MODEL_DIR)


def _show_issues(issues) -> None:
    for issue in issues:
        prefix = f"Row {issue.row}: " if issue.row is not None else ""
        st.warning(prefix + issue.message)


def render_single_prediction(service: PredictionService) -> None:
    metadata = service.metadata
    ranges = metadata["observed_training_ranges"]
    with st.form("single_prediction"):
        st.subheader("Enter soil and seasonal climate conditions")
        columns = st.columns(2)
        values = {}
        for index, feature in enumerate(metadata["numeric_features"]):
            bounds = ranges[feature]
            default = (float(bounds["minimum"]) + float(bounds["maximum"])) / 2
            values[feature] = columns[index % 2].number_input(
                FIELD_LABELS[feature], value=float(default), format="%.3f", key=f"single_{feature}"
            )
        if "state" in metadata.get("categorical_features", []):
            values["state"] = st.selectbox("State", metadata["allowed_states"], index=2)
        submitted = st.form_submit_button("Predict yield class", type="primary")
    if not submitted:
        return
    try:
        result = service.predict(pd.DataFrame([values]))
    except PredictionValidationError as error:
        for issue in error.report.errors:
            st.error(issue.message)
        return
    predicted = result.labels[0]
    confidence = float(result.probabilities.max(axis=1).iloc[0])
    first, second = st.columns(2)
    first.metric("Predicted maize yield class", predicted)
    second.metric("Maximum class probability", f"{confidence:.1%}")
    chart = result.probabilities.iloc[0].rename_axis("Yield class").reset_index(name="Probability")
    figure = px.bar(
        chart, x="Yield class", y="Probability", text=chart["Probability"].map(lambda value: f"{value:.1%}"),
        color="Yield class", color_discrete_map={"Low": "#D55E00", "Moderate": "#E69F00", "High": "#0072B2"},
    )
    figure.update_layout(showlegend=False, yaxis_tickformat=".0%", yaxis_range=[0, 1])
    st.plotly_chart(figure, width="stretch")
    thresholds = metadata["yield_thresholds_tonnes_per_hectare"]
    st.caption(
        f"Frozen class cut points: Low at or below {thresholds['low_upper']:.3f} t/ha; "
        f"Moderate above {thresholds['low_upper']:.3f} and at or below {thresholds['moderate_upper']:.3f} t/ha; "
        f"High above {thresholds['moderate_upper']:.3f} t/ha."
    )
    _show_issues(result.warnings)
    if bool(result.low_confidence[0]):
        st.warning("No class probability reached 50%. Treat this prediction as low confidence.")


def render_batch_prediction(service: PredictionService) -> None:
    st.subheader("Batch CSV prediction")
    st.write("Upload a UTF 8 CSV with the template columns. The limit is 5 MB and 10,000 rows.")
    st.download_button(
        "Download CSV template", TEMPLATE_PATH.read_bytes(), file_name="maize_batch_prediction_template.csv", mime="text/csv"
    )
    upload = st.file_uploader("Upload completed CSV", type=["csv"])
    if upload is None:
        return
    try:
        frame = read_batch_csv(upload.getvalue(), service.metadata)
        result = service.predict(frame)
    except PredictionValidationError as error:
        st.error(f"The batch contains {len(error.report.errors)} validation error(s).")
        issues = pd.DataFrame([issue.__dict__ for issue in error.report.errors + error.report.warnings])
        st.dataframe(issues, width="stretch")
        return
    except ValueError as error:
        st.error(str(error))
        return
    output = result.to_frame()
    st.success(f"Predictions completed for {len(output):,} rows.")
    if result.warnings:
        st.warning(f"{len(result.warnings)} extrapolation warning(s) were recorded.")
    st.dataframe(output.head(100), width="stretch")
    st.download_button(
        "Download predictions", output.to_csv(index=False).encode("utf-8"),
        file_name="maize_yield_class_predictions.csv", mime="text/csv", type="primary",
    )


def main() -> None:
    st.set_page_config(page_title="Southwestern Nigeria Maize Yield Classifier", page_icon="🌽", layout="wide")
    st.title("Southwestern Nigeria Maize Yield Classifier")
    st.write(
        "This research application classifies maize yield conditions as Low, Moderate, or High from seven soil and April to October climate inputs. It covers Ekiti, Lagos, Ogun, Ondo, Osun, and Oyo states."
    )
    st.warning(
        "Scope notice: the climate inputs are complete April to October seasonal summaries, so this is a retrospective end of season classification, not an early season forecast. The deployment artifact was refit on all 150 records after evaluation; the displayed independent test metrics describe the development fitted pipeline before that refit."
    )
    try:
        service = load_service()
    except Exception as error:
        st.error(f"The model files could not be verified: {error}")
        st.stop()
    single, batch, about = st.tabs(["Single prediction", "Batch prediction", "Model information"])
    with single:
        render_single_prediction(service)
    with batch:
        render_batch_prediction(service)
    with about:
        metadata = service.metadata
        st.subheader("Frozen model")
        st.write(f"Selected algorithm: {metadata['selected_model']} ({metadata['feature_specification']} specification)")
        st.write(f"Training coverage: {metadata['training_years'][0]} to {metadata['training_years'][1]}, {metadata['training_rows']} state year observations")
        st.write(f"Independent test macro F1: {metadata['independent_test_metrics']['f1_macro']:.3f}")
        st.write(f"Independent test macro ROC AUC: {metadata['independent_test_metrics']['roc_auc_macro_ovr']:.3f}")
        st.subheader("Limitations")
        for limitation in metadata["limitations"]:
            st.write(f"• {limitation}")
    st.divider()
    st.caption(
        "Decision support only. This model does not provide an exact yield forecast, causal conclusion, fertiliser prescription, insurance decision, or substitute for local agronomic assessment."
    )


if __name__ == "__main__":
    main()
