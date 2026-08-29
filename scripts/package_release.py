#!/usr/bin/env python3
"""Create a deterministic, secret scanned VS Code release archive."""

from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path

ARCHIVE_ROOT = "maize_yield_prediction"
TOP_LEVEL_FILES = {
    ".gitignore", "README.md", "app.py", "pyproject.toml", "requirements.txt", "requirements-dev.txt"
}
ALLOWED_DIRECTORIES = {
    ".streamlit", ".vscode", "config", "data/interim", "data/processed", "data/templates",
    "docs", "models", "results", "scripts", "src", "tests",
    "thesis/assets", "thesis/content", "thesis/evidence", "thesis/output", "thesis/scripts",
}
ALLOWED_RAW_FILES = {
    "data/raw/geoBoundaries-NGA-ADM1.geojson",
    "data/raw/nasa_power_T2M.json",
    "data/raw/nasa_power_RH2M.json",
    "data/raw/nasa_power_PRECTOTCORR.json",
    "data/source_manifest.csv",
    "data/README.md",
}
EXCLUDED_PARTS = {".git", ".venv", "__pycache__", ".pytest_cache", "dist", "rendered"}
EXCLUDED_FILENAMES = {"thesis_assets_montage.png"}
TEXT_SUFFIXES = {".py", ".md", ".txt", ".toml", ".yaml", ".yml", ".json", ".csv"}
SECRET_PATTERNS = [
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"(?i)(?:api[_-]?key|password|client[_-]?secret)\s*[:=]\s*['\"][^'\"]{8,}['\"]"),
]


def _allowed(relative: Path) -> bool:
    if relative.as_posix() in TOP_LEVEL_FILES or relative.as_posix() in ALLOWED_RAW_FILES:
        return True
    for directory in ALLOWED_DIRECTORIES:
        prefix = directory + "/"
        if relative.as_posix().startswith(prefix):
            return True
    return False


def _release_files(project_root: Path) -> list[Path]:
    files = []
    for path in project_root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(project_root)
        if any(part in EXCLUDED_PARTS for part in relative.parts):
            continue
        if relative.name in EXCLUDED_FILENAMES:
            continue
        if relative.name.startswith(".env") or relative.suffix in {".pyc", ".pyo"}:
            continue
        if _allowed(relative):
            files.append(path)
    return sorted(files, key=lambda path: path.relative_to(project_root).as_posix())


def _scan_for_secrets(path: Path) -> None:
    if path.suffix.casefold() not in TEXT_SUFFIXES:
        return
    text = path.read_text(encoding="utf-8", errors="ignore")
    for pattern in SECRET_PATTERNS:
        if pattern.search(text):
            raise ValueError(f"possible credential found in {path.name}")


def build_release_zip(project_root: Path | str, output_path: Path | str) -> Path:
    project_root, output_path = Path(project_root).resolve(), Path(output_path).resolve()
    files = _release_files(project_root)
    required = [project_root / "app.py", project_root / "models" / "maize_yield_classifier.joblib", project_root / "models" / "model_metadata.json"]
    missing = [path for path in required if path not in files]
    if missing:
        raise FileNotFoundError(f"release files missing: {missing}")
    for path in files:
        _scan_for_secrets(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in files:
            relative = path.relative_to(project_root).as_posix()
            info = zipfile.ZipInfo(f"{ARCHIVE_ROOT}/{relative}", date_time=(2026, 8, 28, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, path.read_bytes())
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("dist/maize_yield_prediction_v1.0.0.zip"))
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    print(build_release_zip(root, root / arguments.output))
