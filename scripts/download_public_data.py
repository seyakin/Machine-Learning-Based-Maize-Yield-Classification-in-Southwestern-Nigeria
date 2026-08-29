#!/usr/bin/env python3
"""Download the fixed public source files used by the study."""

from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    with urllib.request.urlopen(url, timeout=300) as response, temporary.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    temporary.replace(destination)


def _md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    grow_zip = RAW / "GROW-Africa-Database.zip"
    if not grow_zip.exists():
        _download(
            "https://zenodo.org/api/records/14961637/files/GROW-Africa-Database.zip/content",
            grow_zip,
        )
    expected = "e7c5b8d4783ab5bfee23ae143203b1af"
    if _md5(grow_zip) != expected:
        raise ValueError("GROW Africa archive checksum mismatch")
    grow_dir = RAW / "GROW-Africa-Database"
    if not grow_dir.exists():
        with zipfile.ZipFile(grow_zip) as archive:
            archive.extractall(RAW)

    boundary = RAW / "geoBoundaries-NGA-ADM1.geojson"
    if not boundary.exists():
        _download(
            "https://github.com/wmgeolab/geoBoundaries/raw/9469f09/releaseData/gbOpen/NGA/ADM1/geoBoundaries-NGA-ADM1.geojson",
            boundary,
        )

    parameters = ("T2M", "RH2M", "PRECTOTCORR")
    for parameter in parameters:
        destination = RAW / f"nasa_power_{parameter}.json"
        if destination.exists():
            continue
        url = (
            "https://power.larc.nasa.gov/api/temporal/monthly/regional"
            f"?parameters={parameter}&community=AG&longitude-min=2.5&longitude-max=6.5"
            "&latitude-min=5.5&latitude-max=9.5&start=1999&end=2023&format=JSON"
        )
        _download(url, destination)
        with destination.open("r", encoding="utf-8") as handle:
            if len(json.load(handle).get("features", [])) != 63:
                raise ValueError(f"unexpected NASA POWER grid for {parameter}")

    print("Public source downloads verified.")


if __name__ == "__main__":
    main()

