"""Step 2: Clean OCR text while preserving verse numbers, meaningful lines, and metadata."""

from collections import Counter
from dataclasses import dataclass
import re
from typing import Dict, List
import unicodedata

from src.loader import PageRecord
from src.logging_utils import print_banner


# Matches standalone page numbers like "12", "Page 12", "- 12 -", "— 12 —"
# Does NOT match verse numbers like "2.47", "18.66", or "Chapter 2, Verse 47".
STANDALONE_PAGE_NUM_RE = re.compile(
    r"^\s*(?:page\s+|p\.\s*)?[-—–]?\s*\d{1,4}\s*[-—–]?\s*$",
    re.IGNORECASE,
)

# Verse number pattern so we never accidentally strip verse lines as headers/footers
VERSE_MARKER_RE = re.compile(r"(?:\b\d{1,2}\.\d{1,3}\b|।।|॥|\|\|)")

# Common boilerplate / scan watermark patterns
BOILERPLATE_RE = re.compile(
    r"(?:all rights reserved|printed in|downloaded from|digitized by|archive\.org|"
    r"scanned by|www\.|http[s]?://|copyright\s*©)",
    re.IGNORECASE,
)


@dataclass
class CleaningStats:
    """Counters for each cleaning operation."""

    chars_before: int = 0
    chars_after: int = 0
    unicode_fixes: int = 0
    headers_footers_removed: int = 0
    page_numbers_removed: int = 0
    boilerplate_removed: int = 0
    whitespace_chars_removed: int = 0


def _normalize_unicode(text: str) -> tuple[str, int]:
    """Normalize Unicode (NFKC) and remove control/replacement artifacts."""
    normalized = unicodedata.normalize("NFKC", text)
    # Remove soft hyphens, zero-width spaces, replacement chars, and stray control chars
    cleaned = []
    fixes = 0 if normalized == text else 1
    for ch in normalized:
        if ch in ("\ufffd", "\x00", "\xad", "\u200b", "\ufeff"):
            fixes += 1
            continue
        if unicodedata.category(ch).startswith("C") and ch not in ("\n", "\t"):
            fixes += 1
            continue
        cleaned.append(ch)
    return "".join(cleaned), fixes


def _detect_repeated_edge_lines(pages: List[PageRecord]) -> set[str]:
    """Find short header/footer lines repeated across many pages (excluding verse lines)."""
    if len(pages) < 4:
        return set()

    edge_counts: Counter[str] = Counter()
    for page in pages:
        non_empty = [ln.strip() for ln in page.text.splitlines() if ln.strip()]
        if not non_empty:
            continue
        # Inspect top 2 and bottom 2 lines per page as header/footer candidates
        candidates = set(non_empty[:2] + non_empty[-2:])
        for line in candidates:
            if len(line) <= 80 and not VERSE_MARKER_RE.search(line):
                edge_counts[line.lower()] += 1

    min_pages = max(3, int(len(pages) * 0.30))
    return {line for line, count in edge_counts.items() if count >= min_pages}


def clean_pages(pages: List[PageRecord]) -> tuple[List[PageRecord], CleaningStats]:
    """Clean all pages while preserving page numbers, verse numbers, and source metadata."""
    stats = CleaningStats(chars_before=sum(len(p.text) for p in pages))

    repeated_edges = _detect_repeated_edge_lines(pages)
    seen_boilerplate: set[str] = set()
    cleaned_pages: List[PageRecord] = []

    sample_before = ""
    sample_after = ""

    for page in pages:
        if not sample_before and page.text.strip():
            sample_before = page.text.strip()[:300].replace("\n", " ")

        text, u_fixes = _normalize_unicode(page.text)
        stats.unicode_fixes += u_fixes

        kept_lines: List[str] = []
        raw_lines = text.splitlines()
        for idx, raw_line in enumerate(raw_lines):
            stripped = raw_line.strip()
            if not stripped:
                kept_lines.append("")
                continue

            # 1. Remove standalone page numbers (never verse numbers like 2.47)
            if STANDALONE_PAGE_NUM_RE.match(stripped):
                stats.page_numbers_removed += 1
                continue

            # 2. Remove repeated headers/footers detected at page edges
            is_edge = idx < 3 or idx >= len(raw_lines) - 3
            if is_edge and stripped.lower() in repeated_edges:
                stats.headers_footers_removed += 1
                continue

            # 3. Remove duplicate boilerplate / scan watermark lines
            low = stripped.lower()
            if BOILERPLATE_RE.search(stripped):
                if low in seen_boilerplate or len(stripped) < 120:
                    seen_boilerplate.add(low)
                    stats.boilerplate_removed += 1
                    continue
                seen_boilerplate.add(low)

            # Collapse internal horizontal whitespace
            norm_line = re.sub(r"[ \t]+", " ", stripped)
            stats.whitespace_chars_removed += max(0, len(raw_line) - len(norm_line))
            kept_lines.append(norm_line)

        joined = "\n".join(kept_lines)
        # Collapse 3+ consecutive newlines to 2
        collapsed = re.sub(r"\n{3,}", "\n\n", joined).strip()
        stats.whitespace_chars_removed += max(0, len(joined) - len(collapsed))

        if not sample_after and collapsed:
            sample_after = collapsed[:300].replace("\n", " ")

        cleaned_pages.append(
            PageRecord(
                page_number=page.page_number,
                source_file=page.source_file,
                text=collapsed,
                native_chars=page.native_chars,
                ocr_chars=page.ocr_chars,
                image_count=page.image_count,
            )
        )

    stats.chars_after = sum(len(p.text) for p in cleaned_pages)

    print_banner("STEP 2 · CLEAN")
    print(f"Total Chars Before    : {stats.chars_before:,}")
    print(f"Total Chars After     : {stats.chars_after:,}")
    print(f"Unicode Fixes         : {stats.unicode_fixes:,}")
    print(f"Headers/Footers Rm    : {stats.headers_footers_removed:,}")
    print(f"Page Numbers Rm       : {stats.page_numbers_removed:,}")
    print(f"Boilerplate Rm        : {stats.boilerplate_removed:,}")
    print(f"Whitespace Chars Rm   : {stats.whitespace_chars_removed:,}")
    print(f"Before (300 chars)    : {sample_before!r}")
    print(f"After  (300 chars)    : {sample_after!r}")

    return cleaned_pages, stats
