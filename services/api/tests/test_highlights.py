import pymupdf

from app.services import highlights


def test_highlight_chunk_returns_pdf_space_rects(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    document = pymupdf.open()
    page = document.new_page(width=612, height=792)
    page.insert_text((72, 72), "CD4 testing is the preferred method.", fontsize=12)
    document.save(pdf_path)
    document.close()

    result = highlights.highlight_chunk(
        pdf_path, 1, "CD4 testing is the preferred method."
    )

    assert result["page"] == 1
    assert result["width"] == 612
    assert result["height"] == 792
    assert result["rects"]
    assert all(
        0 <= rect["x0"] <= rect["x1"] <= 612
        and 0 <= rect["y0"] <= rect["y1"] <= 792
        for rect in result["rects"]
    )
    # PDF user space has a bottom-left origin: text near the top has large y.
    assert result["rects"][0]["y0"] > 600


def test_norm_text_repairs_ligatures_and_hyphen_join():
    assert highlights._norm_text("The ef\ufb01cacy of hy-\npotension") == (
        "The efficacy of hypotension"
    )
    assert highlights._norm_text("ef\u00b7cacy") == "efcacy"


def test_highlight_matches_repaired_text_with_hyphen_join(tmp_path):
    pdf_path = tmp_path / "repaired.pdf"
    document = pymupdf.open()
    page = document.new_page(width=612, height=792)
    page.insert_text((72, 72), "The efficacy of hy-", fontsize=12)
    page.insert_text((72, 90), "potension therapy was assessed.", fontsize=12)
    document.save(pdf_path)
    document.close()

    # Chunk text has repaired hyphen join (hypotension).
    result = highlights.highlight_chunk(
        pdf_path, 1, "The efficacy of hypotension therapy was assessed."
    )
    assert result["rects"]


def test_highlight_handles_cropbox_offset_and_rotation(tmp_path):
    pdf_path = tmp_path / "rotated.pdf"
    document = pymupdf.open()
    page = document.new_page(width=300, height=500)
    page.insert_text((60, 80), "Rotated Crop Text", fontsize=12)
    page.set_cropbox(pymupdf.Rect(20, 30, 280, 470))
    page.set_rotation(90)
    document.save(pdf_path)
    document.close()

    result = highlights.highlight_chunk(pdf_path, 1, "Rotated Crop Text")
    assert result["width"] == 260
    assert result["height"] == 440
    assert result["rects"]
    # PDF user space is absolute CropBox space (x 20..280, y 30..470).
    assert all(
        20 <= rect["x0"] <= rect["x1"] <= 280
        and 30 <= rect["y0"] <= rect["y1"] <= 470
        for rect in result["rects"]
    )


def test_highlight_falls_back_to_stored_bboxes(tmp_path):
    pdf_path = tmp_path / "fallback.pdf"
    document = pymupdf.open()
    page = document.new_page(width=612, height=792)
    page.insert_text((72, 72), "Unrelated page text.", fontsize=12)
    document.save(pdf_path)
    document.close()

    result = highlights.highlight_chunk(
        pdf_path,
        1,
        "Text that does not exist in the raw PDF layer at all.",
        bboxes=[[72, 60, 300, 78]],
    )
    assert len(result["rects"]) == 1
    assert result["rects"][0]["x0"] == 72
    assert result["rects"][0]["y1"] == 792 - 60


def test_highlight_table_returns_pdf_space_bbox(tmp_path):
    pdf_path = tmp_path / "table.pdf"
    document = pymupdf.open()
    document.new_page(width=612, height=792)
    document.save(pdf_path)
    document.close()

    result = highlights.highlight_table(pdf_path, 1, [56, 50, 552, 720])
    assert len(result["rects"]) == 1
    rect = result["rects"][0]
    assert rect["x0"] == 56 and rect["x1"] == 552
    assert rect["y0"] == 72 and rect["y1"] == 742
