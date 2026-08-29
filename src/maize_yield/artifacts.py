"""Versioned model serialization with integrity verification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib

from .provenance import sha256_file


def save_model_bundle(
    model: Any,
    metadata: dict[str, Any],
    model_path: Path | str,
    metadata_path: Path | str,
) -> dict[str, Any]:
    model_path, metadata_path = Path(model_path), Path(metadata_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path, compress=3)
    complete = dict(metadata)
    complete["model_sha256"] = sha256_file(model_path)
    metadata_path.write_text(json.dumps(complete, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return complete


def load_model_bundle(
    model_path: Path | str,
    metadata_path: Path | str,
) -> tuple[Any, dict[str, Any]]:
    model_path, metadata_path = Path(model_path), Path(metadata_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("schema_version") != "1.0":
        raise ValueError("unsupported model metadata schema")
    expected = metadata.get("model_sha256")
    actual = sha256_file(model_path)
    if expected != actual:
        raise ValueError("model artifact checksum mismatch")
    return joblib.load(model_path), metadata

