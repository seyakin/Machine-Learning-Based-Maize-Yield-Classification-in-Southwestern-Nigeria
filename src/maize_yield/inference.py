"""Checksummed, offline maize yield prediction service."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .artifacts import load_model_bundle
from .schema import ValidationIssue, ValidationReport, validate_prediction_frame


class PredictionValidationError(ValueError):
    def __init__(self, report: ValidationReport):
        self.report = report
        summary = "; ".join(issue.message for issue in report.errors[:10])
        super().__init__(summary or "prediction input validation failed")


@dataclass
class PredictionResult:
    input_frame: pd.DataFrame
    labels: list[str]
    probabilities: pd.DataFrame
    warnings: list[ValidationIssue]
    low_confidence: np.ndarray
    metadata: dict[str, Any]

    def to_frame(self) -> pd.DataFrame:
        output = self.input_frame.reset_index(drop=True).copy()
        output["predicted_class"] = self.labels
        for label in self.probabilities.columns:
            output[f"probability_{label.lower()}"] = self.probabilities[label].to_numpy()
        output["maximum_probability"] = self.probabilities.max(axis=1).to_numpy()
        output["low_confidence"] = self.low_confidence
        warning_rows = {issue.row for issue in self.warnings if issue.row is not None}
        output["input_warning"] = [index + 1 in warning_rows for index in range(len(output))]
        output["model_name"] = self.metadata.get("selected_model", "")
        output["model_version"] = self.metadata.get("schema_version", "")
        return output


@dataclass
class PredictionService:
    model: Any
    metadata: dict[str, Any]

    @classmethod
    def from_directory(cls, directory: Path | str) -> "PredictionService":
        directory = Path(directory)
        model, metadata = load_model_bundle(
            directory / "maize_yield_classifier.joblib",
            directory / "model_metadata.json",
        )
        return cls(model, metadata)

    def predict(self, frame: pd.DataFrame) -> PredictionResult:
        report = validate_prediction_frame(frame, self.metadata)
        if report.errors:
            raise PredictionValidationError(report)
        features = list(self.metadata["numeric_features"]) + list(self.metadata.get("categorical_features", []))
        clean = report.cleaned_frame[features]
        raw = self.model.predict_proba(clean)
        estimator_classes = [int(value) for value in self.model.classes_]
        class_labels = list(self.metadata["class_labels"])
        class_codes = self.metadata["class_codes"]
        ordered_columns = [estimator_classes.index(int(class_codes[label])) for label in class_labels]
        ordered_probability = raw[:, ordered_columns]
        probabilities = pd.DataFrame(ordered_probability, columns=class_labels)
        labels = [class_labels[index] for index in ordered_probability.argmax(axis=1)]
        threshold = float(self.metadata.get("low_confidence_probability", 0.50))
        low_confidence = ordered_probability.max(axis=1) < threshold
        return PredictionResult(clean, labels, probabilities, report.warnings, low_confidence, self.metadata)


def read_batch_csv(
    payload: bytes,
    metadata: dict[str, Any],
    max_rows: int = 10_000,
    max_bytes: int = 5 * 1024 * 1024,
) -> pd.DataFrame:
    if not payload:
        raise ValueError("The uploaded CSV is empty.")
    if len(payload) > max_bytes:
        raise ValueError("The uploaded CSV exceeds the 5 MB limit.")
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("The uploaded file must use UTF 8 encoding.") from error
    try:
        header = next(csv.reader(io.StringIO(text)))
    except (StopIteration, csv.Error) as error:
        raise ValueError("The uploaded CSV has no readable header.") from error
    normalised = [name.strip().casefold() for name in header]
    if len(normalised) != len(set(normalised)):
        raise ValueError("The uploaded CSV contains duplicate column names.")
    try:
        frame = pd.read_csv(io.StringIO(text))
    except Exception as error:
        raise ValueError("The uploaded CSV could not be parsed.") from error
    if frame.empty:
        raise ValueError("The uploaded CSV contains no data rows.")
    if len(frame) > max_rows:
        raise ValueError("Batch prediction is limited to 10,000 rows.")
    report = validate_prediction_frame(frame, metadata)
    if report.errors:
        raise PredictionValidationError(report)
    return report.cleaned_frame

