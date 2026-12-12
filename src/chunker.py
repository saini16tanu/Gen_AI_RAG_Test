"""Step 3: Page-safe semantic chunking using SBERT cosine similarity."""

from dataclasses import dataclass
import re
from typing import List

import numpy as np

from src.embedder import Embedder
from src.loader import PageRecord
from src.logging_utils import print_banner


# Split on sentence-ending punctuation or verse double-dandas followed by whitespace
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।॥])\s+|\n{2,}")


@dataclass
class Chunk:
    """A single semantic chunk tied to one page."""

    chunk_id: str
    page_number: int
    source_file: str
    chunk_index: int
    text: str

    @property
    def char_count(self) -> int:
        return len(self.text)


def _split_long_unit(unit: str, max_unit_chars: int) -> List[str]:
    """Split an unusually long unit at word boundaries without dropping any text."""
    if len(unit) <= max_unit_chars:
        return [unit]

    words = unit.split()
    pieces: List[str] = []
    current: List[str] = []
    current_len = 0

    for word in words:
        added = len(word) + (1 if current else 0)
        if current and current_len + added > max_unit_chars:
            pieces.append(" ".join(current))
            current = [word]
            current_len = len(word)
        else:
            current.append(word)
            current_len += added

    if current:
        pieces.append(" ".join(current))
    return pieces


def split_into_units(text: str, max_unit_chars: int = 800) -> List[str]:
    """Split page text into sentence/verse units, capping unit length safely."""
    raw_units = [u.strip() for u in SENTENCE_SPLIT_RE.split(text.strip()) if u.strip()]
    units: List[str] = []
    for unit in raw_units:
        # Collapse single newlines inside a unit to spaces for clean embedding
        clean_unit = re.sub(r"\s+", " ", unit).strip()
        if clean_unit:
            units.extend(_split_long_unit(clean_unit, max_unit_chars))
    return units


def semantic_chunk_pages(
    pages: List[PageRecord],
    embedder: Embedder,
    similarity_threshold: float = 0.55,
    min_chunk_chars: int = 200,
    max_chunk_chars: int = 1200,
    max_unit_chars: int = 800,
) -> List[Chunk]:
    """Group neighbouring units per page by SBERT cosine similarity without crossing pages."""
    all_chunks: List[Chunk] = []

    for page in pages:
        if not page.text.strip():
            continue

        units = split_into_units(page.text, max_unit_chars=max_unit_chars)
        if not units:
            continue

        if len(units) == 1:
            all_chunks.append(
                Chunk(
                    chunk_id=f"p{page.page_number:04d}_c001",
                    page_number=page.page_number,
                    source_file=page.source_file,
                    chunk_index=1,
                    text=units[0],
                )
            )
            continue

        unit_vecs = embedder.encode_texts(units)
        # Embeddings are L2-normalized, so dot product == cosine similarity
        sims = [float(np.dot(unit_vecs[i], unit_vecs[i + 1])) for i in range(len(units) - 1)]

        page_groups: List[str] = []
        current_units: List[str] = [units[0]]
        current_len = len(units[0])

        for i in range(1, len(units)):
            next_unit = units[i]
            sim = sims[i - 1]
            candidate_len = current_len + 1 + len(next_unit)

            # Split if adding next_unit exceeds max_chunk_chars,
            # OR if similarity drops below threshold AND we already met min_chunk_chars.
            should_split = (candidate_len > max_chunk_chars) or (
                sim < similarity_threshold and current_len >= min_chunk_chars
            )

            if should_split:
                page_groups.append(" ".join(current_units))
                current_units = [next_unit]
                current_len = len(next_unit)
            else:
                current_units.append(next_unit)
                current_len = candidate_len

        if current_units:
            last_text = " ".join(current_units)
            # Merge a tiny trailing fragment into previous chunk on the same page if it fits
            if page_groups and len(last_text) < min_chunk_chars and len(page_groups[-1]) + 1 + len(last_text) <= max_chunk_chars:
                page_groups[-1] = f"{page_groups[-1]} {last_text}"
            else:
                page_groups.append(last_text)

        for idx, group_text in enumerate(page_groups, start=1):
            all_chunks.append(
                Chunk(
                    chunk_id=f"p{page.page_number:04d}_c{idx:03d}",
                    page_number=page.page_number,
                    source_file=page.source_file,
                    chunk_index=idx,
                    text=group_text,
                )
            )

    lengths = [c.char_count for c in all_chunks] or [0]
    print_banner("STEP 3 · CHUNK (SEMANTIC)")
    print(f"Chunker Model         : {embedder.model_id}")
    print(
        f"Parameters            : threshold={similarity_threshold}, "
        f"min_chars={min_chunk_chars}, max_chars={max_chunk_chars}, unit_cap={max_unit_chars}"
    )
    print(f"Chunk Count           : {len(all_chunks)}")
    print(
        f"Length (min/avg/max)  : {min(lengths)} / {sum(lengths)/len(lengths):.1f} / {max(lengths)} chars"
    )
    for sample in all_chunks[:2]:
        preview = sample.text[:200].replace("\n", " ")
        print(f"Sample [{sample.chunk_id} | p.{sample.page_number}]: {preview!r}")

    return all_chunks
