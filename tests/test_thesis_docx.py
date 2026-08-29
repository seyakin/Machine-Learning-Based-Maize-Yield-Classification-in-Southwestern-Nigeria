from pathlib import Path

import pytest
from docx import Document

from thesis.scripts.build_thesis import build_document


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def thesis_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    output = tmp_path_factory.mktemp("generated_thesis") / "Maize_Yield_Thesis_Southwestern_Nigeria.docx"
    return build_document(output, {})


def test_final_thesis_contains_required_sections_tables_and_figures(thesis_path: Path):
    document = Document(thesis_path)
    paragraph_text = [paragraph.text.strip() for paragraph in document.paragraphs]

    for heading in [
        "CERTIFICATION",
        "ABSTRACT",
        "Chapter One",
        "Chapter Two",
        "Chapter Three",
        "Chapter Four",
        "Chapter Five",
        "Bibliography",
        "Appendices",
        "Bio Data",
        "Compliance Report",
    ]:
        assert heading in paragraph_text

    assert paragraph_text.count("Endnotes") == 4
    assert len(document.tables) == 34
    assert len(document.inline_shapes) == 18


def test_final_thesis_uses_superscript_in_text_citations(thesis_path: Path):
    document = Document(thesis_path)
    superscript_runs = [
        run.text
        for paragraph in document.paragraphs
        for run in paragraph.runs
        if run.font.superscript is True and run.text.strip()
    ]

    assert len(superscript_runs) >= 40
    assert all(any(character.isdigit() for character in text) for text in superscript_runs)


def test_final_thesis_heading_styles_are_black(thesis_path: Path):
    document = Document(thesis_path)

    for style_name in [
        "Heading 1",
        "Heading 2",
        "Heading 3",
        "Front Heading",
        "Chapter Label",
        "Chapter Title",
        "Caption Text",
        "Table Note",
        "Endnote Text",
    ]:
        assert str(document.styles[style_name].font.color.rgb) == "000000"
