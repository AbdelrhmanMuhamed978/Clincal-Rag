"""Debug chunking pipeline step-by-step."""
import json
from pathlib import Path

# Read the chunker
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "services" / "api"))

from app.rag import chunker

# Sample page text (from your screenshot - page 6 of ESC guideline)
SAMPLE_PAGE = """1. Preamble
Guidelines evaluate and summarize available evidence, with the aim of assisting health professionals in proposing the best diagnostic or therapeutic approach for an individual patient with a given condition. Guidelines are intended for use by health professionals and the European Society of Cardiology (ESC) makes the Guidelines freely available. ESC Guidelines do not override the individual responsibility of health professionals to make appropriate and accurate decisions in consideration of each patient's health condition and in consultation with that patient or the patient's caregiver where appropriate and/or necessary. It is also the health professional's responsibility to verify the rules and regulations applicable in each country to drugs and devices at the time of prescription, and, where appropriate, to respect the ethical rules of their profession. ESC Guidelines represent the official position of the ESC on a given topic and are regularly updated. ESC Policies and Procedures for formulating and issuing ESC Guidelines can be found on the ESC website (https://www.escardio.org/Guidelines). The Members of this Task Force were selected by the ESC to represent professionals involved with the medical care of patients with this pathology.

© ESC 2023
6
ESC Guidelines
Downloaded from https://academic.oup.com/eurheartj/advance-article/doi/10.1093/eurheartj/ehad191/7242107 by guest on 26 August 2023

Table 1 Classes of recommendations
Definition | Wording to use
Class I | Evidence and/or general agreement that a given treatment or procedure is beneficial, useful, effective. | Is recommended or is indicated
Class II | Conflicting evidence and/or a divergence of opinion about the usefulness/efficacy of the given treatment or procedure.
Class IIa | Weight of evidence/opinion is in favour of usefulness/efficacy. | Should be considered
Class IIb | Usefulness/efficacy is less well established by evidence/opinion. | May be considered
Class III | Evidence or general agreement that the given treatment or procedure is not useful/effective, and in some cases may be harmful. | Is not recommended

Table 2 Levels of evidence
Level of evidence A | Data derived from multiple randomized clinical trials or meta-analyses.
Level of evidence B | Data derived from a single randomized clinical trial or large non-randomized studies.
Level of evidence C | Consensus of opinion of the experts and/or small studies, retrospective studies, registries."""

# Step 1: Show heading detection
print("=" * 80)
print("STEP 1: Heading Detection")
print("=" * 80)
lines = SAMPLE_PAGE.splitlines()
for i, line in enumerate(lines[:20]):
    is_h = chunker.is_heading(line)
    print(f"Line {i:2d}: [{'HEADING' if is_h else '     '}] {line[:80]}")

# Step 2: Show block splitting
print("\n" + "=" * 80)
print("STEP 2: Block Splitting (by headings)")
print("=" * 80)
blocks = []
current = []
for line in lines:
    if chunker.is_heading(line) and current:
        blocks.append("\n".join(current).strip())
        current = [line]
    else:
        current.append(line)
if current:
    blocks.append("\n".join(current).strip())

for i, block in enumerate(blocks):
    print(f"\nBlock {i} ({len(block)} chars, {chunker._tok(block)} tokens):")
    print(block[:200])
    if len(block) > 200:
        print("...")

# Step 3: Show chunking with current settings
print("\n" + "=" * 80)
print("STEP 3: Chunking (max_tokens=400, min_tokens=80, overlap=50)")
print("=" * 80)
chunks = chunker.split_page(
    SAMPLE_PAGE,
    max_tokens=400,
    min_tokens=80,
    detect_headings=True,
    overlap_tokens=50,
)

for i, chunk in enumerate(chunks):
    print(f"\nChunk {i} ({chunker._tok(chunk['text'])} tokens, section={chunk.get('section')}):")
    print(chunk['text'][:300])
    if len(chunk['text']) > 300:
        print("...")

# Step 4: Show what the issue is
print("\n" + "=" * 80)
print("STEP 4: Issue Analysis")
print("=" * 80)
print("\nPROBLEM: The preamble text and footer metadata are in the same block,")
print("but the footer ('© ESC 2023\\n6\\nESC Guidelines...') is being treated")
print("as separate content because it appears after a paragraph break.")
print("\nThe chunker splits by:")
print("1. Headings (creates blocks)")
print("2. Recommendation segments (further splits)")
print("3. Sentences (if block > max_tokens)")
print("\nBut it does NOT keep entire sections together if they fit within max_tokens.")
