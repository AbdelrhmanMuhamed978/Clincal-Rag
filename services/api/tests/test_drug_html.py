"""Drug HTML sanitizer + table-aware section chunking tests (DB-free)."""
from __future__ import annotations

from app.rag import drug_html


def words(text: str) -> int:
    return len(text.split())


def test_scripts_styles_and_internal_links_removed_text_kept():
    html = (
        "<div><script>alert('x')</script><style>.a{}</style>"
        "<p>Amoxicillin <a href='urn:document:123'>renal dosing</a> and "
        "<a href='index:123'>index link</a>.</p></div>"
    )
    text = drug_html.clean_html(html)
    assert "script" not in text and "alert" not in text
    assert "renal dosing" in text and "index link" in text
    assert "urn:" not in text and "index:" not in text
    assert "<" not in text


def test_sub_sup_and_clinical_symbols_preserved():
    text = drug_html.clean_html(
        "<p>alpha<sub>1</sub>-blocker, m<sup>2</sup>, PaO2/FiO2, "
        "dose &ge; 5 mg &le; 10 mg, 5 &micro;g at 37 &deg;C</p>"
    )
    assert "alpha₁-blocker" in text
    assert "m²" in text
    assert "≥" in text and "≤" in text
    assert "µ" in text and "°" in text


def test_hidden_tooltips_dropped():
    text = drug_html.clean_html(
        "<p>Visible<span style='display:none'>secret</span>"
        "<span class='tooltip'>tip</span></p>"
    )
    assert "Visible" in text
    assert "secret" not in text and "tip" not in text


def test_table_rows_keep_headers_and_caption():
    html = (
        "<table><caption>Renal dosing</caption>"
        "<tr><th>GFR</th><th>Dose</th></tr>"
        "<tr><td>&ge; 60</td><td>500 mg</td></tr>"
        "<tr><td>30-59</td><td>250 mg</td></tr></table>"
    )
    text = drug_html.clean_html(html)
    assert "Table: Renal dosing" in text
    assert "Columns: GFR | Dose" in text
    assert "GFR: ≥ 60" in text and "Dose: 500 mg" in text
    assert "GFR: 30-59" in text


def test_table_groups_repeat_header_when_split():
    rows = [[f"band{i}", f"{i} mg"] for i in range(30)]
    groups = drug_html.table_to_groups("T", ["GFR", "Dose"], rows, max_rows_per_group=10)
    assert len(groups) == 3
    for group in groups:
        assert group.startswith("Table: T")
        assert "Columns: GFR | Dose" in group


def test_list_hierarchy_preserved():
    text = drug_html.clean_html("<ul><li>Adult<ul><li>Child dose</li></ul></li></ul>")
    assert "- Adult" in text
    assert "  - Child dose" in text


def test_split_section_text_exact_spans_and_limit():
    text = "\n\n".join(f"Paragraph {i} " + ("word " * 40) for i in range(6))
    spans = drug_html.split_section_text(text, max_tokens=60, count_tokens=words)
    assert len(spans) > 1
    for span in spans:
        assert text[span["charStart"]:span["charEnd"]] == span["text"]
        assert words(span["text"]) <= 60 or len(span["text"].split("\n\n")) == 1
    rebuilt = " ".join(span["text"] for span in spans)
    for i in range(6):
        assert f"Paragraph {i}" in rebuilt


def test_short_section_returns_single_span():
    text = "Short dosing section."
    spans = drug_html.split_section_text(text, max_tokens=100, count_tokens=words)
    assert spans == [{"text": text, "charStart": 0, "charEnd": len(text)}]


def test_oversized_table_block_splits_on_rows_repeating_header():
    lines = ["Table: Big", "Columns: GFR | Dose"] + [
        f"Row: GFR: {i}; Dose: {i} mg " + ("x " * 20) for i in range(8)
    ]
    text = "\n".join(lines)
    spans = drug_html.split_section_text(text, max_tokens=60, count_tokens=words)
    assert len(spans) >= 2
    for span in spans:
        if "Row:" in span["text"]:
            assert "Columns: GFR | Dose" in span["text"]


def test_build_section_chunks_stamps_metadata():
    chunks = drug_html.build_section_chunks(
        "500 mg every 8 hours. Renal adjustment required.",
        metadata={"drugId": "drug:amoxicillin", "sectionLabel": "Dosing: Adult"},
        max_tokens=100,
        count_tokens=words,
    )
    assert chunks[0]["drugId"] == "drug:amoxicillin"
    assert chunks[0]["sectionLabel"] == "Dosing: Adult"
    assert chunks[0]["verbatim"] is True
    assert chunks[0]["charStart"] == 0
