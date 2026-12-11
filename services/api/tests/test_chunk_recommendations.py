from app.rag import chunker

PAGE = (
    "Diagnostic Evaluation\n"
    "1.\n"
    "Routine history, physical examination, and laboratory studies will identify most "
    "patients with suspected intra-abdominal infection (A-II).\n"
    "2.\n"
    "In adult patients not undergoing immediate laparotomy, computed tomography (CT) "
    "scan is the imaging modality of choice to determine the presence of infection (B-II).\n"
)


def test_numbered_recommendations_become_separate_chunks_with_grades():
    chunks = chunker.chunk_pages([{"page": 2, "text": PAGE}], max_tokens=400)
    recs = [chunk for chunk in chunks if chunk.get("recommendation")]
    assert [chunk["recommendation"] for chunk in recs] == [1, 2]
    assert [chunk["grade"] for chunk in recs] == ["A-II", "B-II"]
    assert "Routine history" in recs[0]["text"]
    assert "\n1.\n" in "\n" + recs[0]["text"]
    assert "computed tomography" in recs[1]["text"]
    assert all(chunk["verbatim"] for chunk in recs)


def test_numbered_list_without_grade_is_left_alone():
    text = (
        "References\n"
        "1.\n"
        "Author A, Author B. A randomised trial. N Engl J Med. 2010.\n"
        "2.\n"
        "Author C. Another trial. Lancet. 2011.\n"
    )
    chunks = chunker.chunk_pages([{"page": 9, "text": text}], max_tokens=400)
    assert not any(chunk.get("recommendation") for chunk in chunks)


def test_oversized_recommendation_is_packed_and_keeps_metadata():
    body = " ".join(
        f"Recommendation step {index} advises prompt source control." 
        for index in range(1, 91)
    )
    page = f"1.\n{body} (A-I)."
    chunks = chunker.chunk_pages([{"page": 3, "text": page}], max_tokens=200)
    recs = [chunk for chunk in chunks if chunk.get("recommendation")]
    assert len(recs) >= 2
    assert all(chunk["grade"] == "A-I" for chunk in recs)
    assert all(chunk["recommendation"] == 1 for chunk in recs)
    assert [chunk.get("recommendationPart") for chunk in recs] == list(
        range(1, len(recs) + 1)
    )