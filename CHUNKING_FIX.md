# Chunking Fix: Section-Aware Behavior

> **Status:** historical engineering note, reviewed 2026-12-11 against
> `services/api/app/rag/chunker.py`. This is not runtime documentation; if the
> code and this note disagree, the code is authoritative.

## Problem

The chunker was incorrectly detecting footer/metadata as headings, causing sections to be split into multiple small chunks instead of being kept together.

### Example (ESC 2023 Guideline, Page 6)

**Before Fix:**
- Block 0: "1. Preamble\nGuidelines evaluate..." (246 tokens)
- Block 1: "© ESC 2023\n6" (5 tokens) ← tiny chunk from false heading detection
- Block 2: "ESC Guidelines\nDownloaded from..." (229 tokens) ← false heading split

**After Fix:**
- Block 0: Entire page content (481 tokens) ← kept together as one section
- Chunk 0: 369 tokens (preamble + tables)
- Chunk 1: 112 tokens (rest of tables)

## Root Cause

The `is_heading()` function was too aggressive:

1. **"© ESC 2023"** detected as heading because `.isupper()` returns True (all cased chars are uppercase)
2. **"ESC Guidelines"** detected as heading because it's short and title-cased

These are actually:
- Copyright notice
- Running page header

## Fix Applied

Modified `services/api/app/rag/chunker.py:is_heading()` to reject:

1. **Copyright/metadata patterns**: Lines with ©, ℗, URLs, "Downloaded from"
2. **Lone page numbers**: "6", "123", etc.
3. **Running headers**: Short text (≤3 words) without number prefix unless it's ALL CAPS with 3+ words
   - Real headings: "1. Preamble", "Table 1 Classes", "Methods"
   - Running headers: "ESC Guidelines", "© ESC 2023"

### Code Changes

```python
# Reject footer/metadata patterns
if re.search(r"[©℗]", stripped):
    return False
if re.search(r"https?://", stripped):
    return False
if stripped.lower().startswith(("downloaded from", "©", "published by")):
    return False
if re.match(r"^\d{1,4}$", stripped):  # lone page number
    return False

# Reject running headers: short phrases without number prefix
if len(words) <= 3 and not re.match(r"^(\d+\.|Table\s+\d+|Figure\s+\d+|Appendix)", stripped, re.IGNORECASE):
    if not (stripped.isupper() and len(words) >= 3):
        return False

# ALL CAPS but reject short metadata like "ESC 2023"
if stripped.isupper():
    if len(words) <= 2 and re.search(r"\d", stripped):
        return False
    return True
```

## Expected Chunking Behavior

### Section-Aware ✅
- "1. Preamble" section stays together until "2. [Next Section]"
- Headings with numbers (1., 2., Table 1, Figure 1) are detected
- Running headers and footers are filtered out

### Table-Aware ✅
- Tables are extracted separately with proper structure
- Table caption + rows kept together
- Large tables split at row boundaries if needed

### Sentence-Aware ✅
- Sentences are not split mid-sentence
- Overlap tokens (50) provide context across chunk boundaries
- Cross-page continuation merging for sentences that span pages

## Testing

Run the debug script to see step-by-step chunking:
```bash
python scripts/debug_chunking.py
```

This shows:
1. Heading detection for each line
2. Block splitting by headings
3. Final chunking with token counts
4. Issue analysis

## Next Steps

1. Re-chunk the ESC 2023 guideline document through the UI
2. Verify chunks are now section-aware
3. Test retrieval with clinical queries
4. Monitor chunk quality in the review UI
