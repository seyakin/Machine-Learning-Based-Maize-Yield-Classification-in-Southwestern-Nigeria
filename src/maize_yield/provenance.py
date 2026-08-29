"""Public source provenance, checksums, and machine readable manifests."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import yaml


@dataclass(frozen=True)
class SourceRecord:
    source_id: str
    title: str
    url: str
    doi: str
    licence: str
    retrieved_on: str
    units: str
    spatial_resolution: str
    temporal_coverage: str
    transformation: str
    local_path: str = ""
    sha256: str = ""
    checksum_type: str = ""
    source_checksum: str = ""


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_path_set(root: Path | str, paths: Iterable[Path | str]) -> str:
    """Hash an ordered representation of project-relative paths and file bytes."""
    project_root = Path(root).resolve()
    resolved_files: dict[str, Path] = {}
    for path in paths:
        resolved = Path(path).resolve()
        relative = resolved.relative_to(project_root).as_posix()
        if not resolved.is_file():
            raise FileNotFoundError(resolved)
        resolved_files[relative] = resolved

    digest = hashlib.sha256()
    for relative, resolved in sorted(resolved_files.items()):
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        with resolved.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        digest.update(b"\0")
    return digest.hexdigest()


def load_source_records(path: Path | str = Path("config/sources.yaml")) -> list[SourceRecord]:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    rows: list[SourceRecord] = []
    for source_id, values in raw["sources"].items():
        values = dict(values)
        rows.append(
            SourceRecord(
                source_id=source_id,
                title=str(values.get("title", "")),
                url=str(values.get("url", "")),
                doi=str(values.get("doi", "")),
                licence=str(values.get("licence", "")),
                retrieved_on=str(values.get("retrieved_on", "")),
                units=str(values.get("units", "")),
                spatial_resolution=str(values.get("spatial_resolution", "")),
                temporal_coverage=str(values.get("temporal_coverage", "")),
                transformation=str(values.get("transformation", "")),
                sha256=str(values.get("sha256", "")),
                checksum_type=str(values.get("checksum_type", "")),
                source_checksum=str(values.get("checksum", "")),
            )
        )
    return rows


def write_source_manifest(
    records: Iterable[SourceRecord],
    path: Path | str,
    local_paths: dict[str, Path] | None = None,
) -> pd.DataFrame:
    local_paths = local_paths or {}
    destination = Path(path)
    project_root = destination.resolve().parent.parent
    rows: list[dict[str, Any]] = []
    for record in records:
        row = asdict(record)
        local = local_paths.get(record.source_id)
        if local and local.exists():
            resolved = local.resolve()
            try:
                row["local_path"] = resolved.relative_to(project_root).as_posix()
            except ValueError:
                row["local_path"] = ""
            row["sha256"] = sha256_file(local)
        rows.append(row)
    frame = pd.DataFrame(rows).sort_values("source_id").reset_index(drop=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    return frame
