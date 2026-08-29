"""Framework independent validation contract for prediction records."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ValidationIssue:
    row: int | None
    field: str
    value: Any
    message: str
    severity: str


@dataclass
class ValidationReport:
    errors: list[ValidationIssue] = field(default_factory=list)
    warnings: list[ValidationIssue] = field(default_factory=list)
    cleaned_frame: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def is_valid(self) -> bool:
        return not self.errors


def validate_prediction_frame(frame: pd.DataFrame, metadata: dict[str, Any]) -> ValidationReport:
    report = ValidationReport(cleaned_frame=frame.copy())
    numeric_features = list(metadata.get("numeric_features", []))
    categorical_features = list(metadata.get("categorical_features", []))
    required = numeric_features + categorical_features
    missing = [column for column in required if column not in frame.columns]
    for column in missing:
        report.errors.append(ValidationIssue(None, column, None, f"Required column '{column}' is missing.", "error"))
    if missing:
        return report

    physical = metadata.get("advisory_physical_ranges", {})
    observed = metadata.get("observed_training_ranges", {})
    for feature in numeric_features:
        original = report.cleaned_frame[feature]
        booleans = original.map(lambda value: isinstance(value, (bool, np.bool_)))
        numeric = pd.to_numeric(original.mask(booleans), errors="coerce")
        for position, (raw, value, is_boolean) in enumerate(zip(original, numeric, booleans), start=1):
            if is_boolean or pd.isna(value) or not np.isfinite(value):
                report.errors.append(ValidationIssue(position, feature, raw, f"{feature} must be a finite numeric value.", "error"))
                continue
            bounds = physical.get(feature, {})
            minimum, maximum = bounds.get("minimum"), bounds.get("maximum")
            if minimum is not None and value < minimum or maximum is not None and value > maximum:
                report.errors.append(
                    ValidationIssue(position, feature, raw, f"{feature} is outside the physically accepted range {minimum} to {maximum}.", "error")
                )
                continue
            training = observed.get(feature, {})
            training_min, training_max = training.get("minimum"), training.get("maximum")
            if training_min is not None and value < training_min or training_max is not None and value > training_max:
                report.warnings.append(
                    ValidationIssue(position, feature, raw, f"{feature} is outside the model training range {training_min:.3f} to {training_max:.3f}; this prediction is an extrapolation.", "warning")
                )
        report.cleaned_frame[feature] = numeric

    if "state" in categorical_features:
        allowed = set(metadata.get("allowed_states", []))
        state_values = report.cleaned_frame["state"].astype("string").str.strip()
        for position, value in enumerate(state_values, start=1):
            if pd.isna(value) or value not in allowed:
                report.errors.append(
                    ValidationIssue(position, "state", value, f"state must be one of: {', '.join(sorted(allowed))}.", "error")
                )
        report.cleaned_frame["state"] = state_values
    return report

