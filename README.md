"""Clinical guideline assistant (v3.2, accuracy first)

# How a question is answered
1. **Code** reads vitals, labs and drugs from the case (`facts.py`): MAP, shock index, albumin-corrected calcium, qSOFA, abnormal-value flags, brand to generic drug names (e.g. "Targ 80" is read as valsartan and marked "verify").
2. **Code** applies the sourced rule table (`rules.json`) to those values and drugs. No LLM is involved. Each rule lists its sources and caveat.
3. **Planner**: the LLM lists the problems; rule-detected problems the LLM missed are added, so none is silently dropped.
4. **Retrieval per problem** (2 queries, merged, reranker scores kept). Source numbers `S1…` are unique within one problem.
5. **Drafting per problem**: one short LLM call, format `SOURCE / RECOMMENDATION / QUOTE`.
6. **Verification (code only)**: the quote must appear verbatim in the cited source; every number must appear in the source; the wording must be supported by the source text and not stronger than it (suggest vs should). Anything else is rejected and shown separately. Grade, guideline name, page and DRAFT label come from the source header, never from the LLM.
7. Problems with no verified statement are listed as **not covered**.

## Colab
Open `clinical_rag_colab.ipynb` and run the cells in order. Only the chat page is tunnelled; the model server stays on localhost.
"""
