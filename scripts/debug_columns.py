"""Debug two-column PDF text extraction."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "services" / "api"))

from app.rag import pdf_repair
import pymupdf

# Test with a sample two-column PDF page
# For now, show the logic with mock data

print("=" * 80)
print("TWO-COLUMN LAYOUT DETECTION")
print("=" * 80)

# Mock blocks representing a two-column layout
MOCK_BLOCKS = [
    {"bbox": [50, 100, 250, 200], "text": "Left column, paragraph 1"},
    {"bbox": [350, 100, 550, 200], "text": "Right column, paragraph 1"},
    {"bbox": [50, 220, 250, 320], "text": "Left column, paragraph 2"},
    {"bbox": [350, 220, 550, 320], "text": "Right column, paragraph 2"},
]

page_width = 612  # letter size

print("\nOriginal block order (from PyMuPDF):")
for i, block in enumerate(MOCK_BLOCKS):
    center_x = (block["bbox"][0] + block["bbox"][2]) / 2
    print(f"  Block {i}: x_center={center_x:.0f}, text='{block['text']}'")

layout = pdf_repair._detect_column_layout(MOCK_BLOCKS, page_width)
print(f"\nDetected layout: {layout}")

if layout == "two-column":
    sorted_blocks = pdf_repair._sort_blocks_by_columns(MOCK_BLOCKS, page_width)
    print("\nSorted blocks (left column first, then right):")
    for i, block in enumerate(sorted_blocks):
        center_x = (block["bbox"][0] + block["bbox"][2]) / 2
        column = "LEFT" if center_x < page_width / 2 else "RIGHT"
        print(f"  Block {i}: [{column}] x_center={center_x:.0f}, text='{block['text']}'")
    
    print("\nReconstructed page text (column-aware):")
    lines = []
    for block in sorted_blocks:
        lines.extend(block["text"].split("\n"))
    print("\n".join(lines))

print("\n" + "=" * 80)
print("BEFORE vs AFTER")
print("=" * 80)

print("\nBEFORE (naive extraction):")
print("  Left column, paragraph 1")
print("  Right column, paragraph 1")
print("  Left column, paragraph 2")
print("  Right column, paragraph 2")
print("  ^^^^ BROKEN READING ORDER ^^^^")

print("\nAFTER (column-aware extraction):")
print("  Left column, paragraph 1")
print("  Left column, paragraph 2")
print("  Right column, paragraph 1")
print("  Right column, paragraph 2")
print("  ^^^^ CORRECT READING ORDER ^^^^")

print("\n" + "=" * 80)
print("NEXT STEPS")
print("=" * 80)
print("\n1. Re-parse the ESC 2023 guideline PDF")
print("2. Review page 4 chunks - they should now flow correctly")
print("3. The text 'The strength of each recommendation...' should be in one chunk")
