# PDF Extraction & Chunking Fixes

> **Status:** historical engineering note, reviewed 2026-12-11 against
> `services/api/app/rag/chunker.py` and `services/api/app/rag/pdf_repair.py`.
> This is not runtime documentation; the code is authoritative.

## Issue 1: False Heading Detection (Fixed)

### Problem
Footer/metadata text was incorrectly detected as headings, causing sections to be split into multiple small chunks.

**Example (ESC 2023, Page 6):**
- "© ESC 2023" → detected as HEADING ❌
- "ESC Guidelines" → detected as HEADING ❌ (running header)
- "6" → detected as HEADING ❌ (page number)

### Fix
Updated `services/api/app/rag/chunker.py:is_heading()` to reject:
1. Copyright/metadata patterns (©, ℗, URLs, "Downloaded from")
2. Lone page numbers
3. Running headers (short text ≤3 words without number prefix)

### Result
- Entire "1. Preamble" section stays together ✅
- No more tiny chunks from footer text ✅

---

## Issue 2: Two-Column Layout (Fixed)

### Problem
PDF text extraction didn't handle two-column layouts, breaking reading order.

**Example (ESC 2023, Page 4):**
```
BEFORE (naive extraction):
  Left column, paragraph 1
  Right column, paragraph 1  ← WRONG ORDER
  Left column, paragraph 2
  Right column, paragraph 2

Result: "The strength of each" | "Evidence tables..." (broken sentence)
```

### Fix
Added column-aware extraction in `services/api/app/rag/pdf_repair.py`:

1. **`_detect_column_layout()`**: Detects single-column, two-column, or mixed layout
2. **`_sort_blocks_by_columns()`**: Sorts blocks by column position (left first, then right)
3. **`page_content()`**: Rebuilds page text in correct reading order

### Result
```
AFTER (column-aware extraction):
  Left column, paragraph 1
  Left column, paragraph 2   ← CORRECT ORDER
  Right column, paragraph 1
  Right column, paragraph 2

Result: "The strength of each recommendation and the level of evidence..." ✅
```

---

## Debug Scripts

### 1. Heading Detection Debug
```bash
python scripts/debug_chunking.py
```
Shows:
- Heading detection for each line
- Block splitting by headings
- Final chunking with token counts

### 2. Column Layout Debug
```bash
python scripts/debug_columns.py
```
Shows:
- Column layout detection
- Block sorting by column position
- Before/after comparison

---

## Next Steps

### For ESC 2023 Guideline:

1. **Re-parse the PDF** (not just re-chunk):
   - Go to Documents page
   - Click "Rebuild chunks" on the ESC guideline
   - This will re-extract text with column-aware logic

2. **Review page 4 chunks**:
   - The text should now flow correctly across columns
   - "The strength of each recommendation..." should be in one chunk

3. **Review page 6 chunks**:
   - Preamble section should be kept together
   - No more tiny chunks from footer text

4. **Accept chunks and re-index**

---

## Technical Details

### Column Detection Logic
```python
# Detect two-column layout
midpoint = page_width / 2
left_blocks = sum(1 for x in x_positions if x < midpoint - 20)
right_blocks = sum(1 for x in x_positions if x > midpoint + 20)

if left_blocks >= 2 and right_blocks >= 2:
    return "two-column"
```

### Block Sorting
```python
# Sort: left column top-to-bottom, then right column top-to-bottom
left_blocks.sort(key=lambda b: b["bbox"][1])  # y-position
right_blocks.sort(key=lambda b: b["bbox"][1])
return left_blocks + right_blocks
```

### Heading Detection Filters
```python
# Reject copyright/metadata
if re.search(r"[©℗]", stripped):
    return False
if re.search(r"https?://", stripped):
    return False

# Reject running headers (short text without number prefix)
if len(words) <= 3 and not re.match(r"^(\d+\.|Table\s+\d+|Figure\s+\d+)", stripped):
    if not (stripped.isupper() and len(words) >= 3):
        return False
```

---

## Files Modified

1. `services/api/app/rag/chunker.py` - Heading detection fix
2. `services/api/app/rag/pdf_repair.py` - Column-aware extraction
3. `scripts/debug_chunking.py` - Heading debug script (new)
4. `scripts/debug_columns.py` - Column debug script (new)
