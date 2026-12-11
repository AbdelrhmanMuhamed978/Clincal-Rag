from app.rag import pdf_repair


def test_symbol_font_glyphs_are_repaired():
    assert pdf_repair.fix_span("ABCDEF+MathTechnicalP01", "!") == "<"
    assert pdf_repair.fix_span("MathTechnicalP01", "1") == ">"
    assert pdf_repair.fix_span("MathTechnicalP12", "b") == "β"
    assert pdf_repair.fix_span("Universal-GreekwithMathPi", "\x01") == "≥"
    assert pdf_repair.fix_span("Universal-GreekwithMathPi", "\x02") == "≤"
    assert pdf_repair.fix_span("MathTechnicalP03", "p") == "("
    # Unknown fonts and chars are untouched.
    assert pdf_repair.fix_span("Minion-Regular", "!") == "!"
    assert pdf_repair.fix_span("MathTechnicalP01", "x") == "x"


def test_repair_text_dehyphenates_and_expands_ligatures():
    text = "a higher severity of infection\nsuspected intra-abdom-\ninal infection and identiﬁed ﬂora"
    fixed = pdf_repair.repair_text(text)
    assert "intra-abdominal" in fixed
    assert "identiﬁed" not in fixed
    assert "identified" in fixed
    assert "flora" in fixed


def test_repair_text_keeps_real_hyphens_and_uppercase_breaks():
    vocab = {"extended", "spectrum"}
    text = "extended-\nspectrum β-lactamase"
    assert pdf_repair.repair_text(text, vocab) == "extended-spectrum β-lactamase"
    assert pdf_repair.repair_text("ESBL-\nproducing GNB") == "ESBL-producing GNB"


def test_repair_text_joins_suffixed_breaks_without_vocabulary():
    assert pdf_repair.repair_text("treat-\nment failure") == "treatment failure"
    assert pdf_repair.repair_text("man-\nagement plan") == "management plan"


def test_repair_text_keeps_compound_prefixes():
    assert pdf_repair.repair_text("non-\nsteroidal therapy") == "non-steroidal therapy"


def test_repair_rows_cleans_table_cells():
    rows = [["Drug", "Dose"], ["cef-\nepime", "ﬂuid"]]
    fixed = pdf_repair.repair_rows(rows)
    assert fixed[1][0] == "cefepime"
    assert fixed[1][1] == "fluid"
    # Table extraction has no font info; "!" before a number is the "<" glyph.
    rows = [["Resistance", "!20%"], ["Note", "Growth!"]]
    fixed = pdf_repair.repair_rows(rows)
    assert fixed[0][1] == "<20%"
    assert fixed[1][1] == "Growth!"


class _FakePage:
    def __init__(self, blocks):
        self._blocks = blocks

    def get_text(self, _kind):
        return {"blocks": self._blocks}


def test_page_content_handles_page_without_rect():
    # PyMuPDF pages always have .rect; lightweight fakes in tests and repair
    # callers may not. The fallback must be the letter width, not an exception.
    text, blocks = pdf_repair.page_content(_FakePage([]))
    assert text == ""
    assert blocks == []


def test_page_blocks_are_repaired_for_table_pages():
    # Pages with tables rebuild their normal text from blocks, so blocks must
    # already carry the repaired spelling.
    blocks = [
        {
            "type": 0,
            "bbox": [0, 0, 100, 50],
            "lines": [
                {
                    "spans": [
                        {"font": "ABCDEF+Minion", "text": "the heart fail\u00ad"},
                        {"font": "ABCDEF+Minion", "text": "\nure and pri-\nmary care"},
                    ]
                }
            ],
        }
    ]
    text, repaired_blocks = pdf_repair.page_content(_FakePage(blocks))
    assert "\u00ad" not in text
    assert "\u00ad" not in repaired_blocks[0]["text"]
    assert "heart fail\nure" in repaired_blocks[0]["text"]
    assert "pri-\nmary" not in repaired_blocks[0]["text"]