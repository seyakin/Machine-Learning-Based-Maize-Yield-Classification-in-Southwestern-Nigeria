from pathlib import Path

from maize_yield.provenance import SourceRecord, sha256_path_set, write_source_manifest


def test_source_manifest_stores_release_relative_local_paths(tmp_path: Path):
    project = tmp_path / "project"
    local = project / "data" / "raw" / "source.bin"
    local.parent.mkdir(parents=True)
    local.write_bytes(b"public evidence")
    destination = project / "data" / "source_manifest.csv"
    record = SourceRecord(
        source_id="source",
        title="Public source",
        url="https://example.test/source",
        doi="10.0000/example",
        licence="Open",
        retrieved_on="2026-08-29",
        units="unit",
        spatial_resolution="state",
        temporal_coverage="2020 to 2023",
        transformation="none",
    )

    manifest = write_source_manifest([record], destination, {"source": local})

    assert manifest.loc[0, "local_path"] == "data/raw/source.bin"
    assert not Path(manifest.loc[0, "local_path"]).is_absolute()


def test_source_code_digest_is_stable_and_sensitive_to_file_content(tmp_path: Path):
    project = tmp_path / "project"
    (project / "src").mkdir(parents=True)
    first = project / "src" / "first.py"
    second = project / "src" / "second.py"
    first.write_text("VALUE = 1\n", encoding="utf-8")
    second.write_text("VALUE = 2\n", encoding="utf-8")

    digest = sha256_path_set(project, [second, first])

    assert len(digest) == 64
    assert digest == sha256_path_set(project, [first, second])
    second.write_text("VALUE = 3\n", encoding="utf-8")
    assert digest != sha256_path_set(project, [first, second])
