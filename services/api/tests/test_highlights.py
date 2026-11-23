import pymupdf

from app.services import highlights


def test_highlight_chunk_returns_normalized_rects(tmp_path):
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
        0 <= rect["x0"] <= rect["x1"] <= 1
        and 0 <= rect["y0"] <= rect["y1"] <= 1
        for rect in result["rects"]
    )
