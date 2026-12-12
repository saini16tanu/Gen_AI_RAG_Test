"""Unit tests for the RAG pipeline modules (does not replace real corpus submission run)."""

import numpy as np

from src.chunker import Chunk, semantic_chunk_pages, split_into_units
from src.cleaner import clean_pages
from src.evaluator import compute_hit_and_rr, parse_bool, parse_expected_pages
from src.generator import build_context_payload, extract_cited_pages, validate_citations
from src.loader import PageRecord
from src.retriever import RetrievedChunk, fuse_rrf


class DummyEmbedder:
    """Deterministic unit-test stub for Embedder without downloading HuggingFace models."""

    model_id = "dummy-test-embedder"
    dimension = 4

    def encode_texts(self, texts, batch_size=32):
        vecs = []
        for t in texts:
            # Simple deterministic vector based on character sums
            v = np.array(
                [
                    float(len(t) % 7 + 1),
                    float(sum(ord(c) for c in t[:10]) % 11 + 1),
                    float(t.count("a") + 1),
                    1.0,
                ],
                dtype=np.float32,
            )
            v /= np.linalg.norm(v)
            vecs.append(v)
        return np.vstack(vecs)


def test_cleaner_preserves_verses_and_removes_headers_and_page_nums():
    pages = [
        PageRecord(i, "gita.pdf", f"BHAGAVAD GITA HEADER\n2.47 Perform your duty.\n- {i} -\n")
        for i in range(1, 6)
    ]
    cleaned, stats = clean_pages(pages)
    assert stats.headers_footers_removed == 5
    assert stats.page_numbers_removed == 5
    for p in cleaned:
        assert "2.47 Perform your duty." in p.text
        assert "BHAGAVAD GITA HEADER" not in p.text


def test_chunker_never_crosses_pages_and_preserves_long_units():
    long_sentence = " ".join(f"word{i}" for i in range(250))  # > 800 chars
    units = split_into_units(long_sentence, max_unit_chars=200)
    assert len(units) > 1
    assert " ".join(units) == long_sentence

    pages = [
        PageRecord(1, "gita.pdf", "First page sentence one. First page sentence two."),
        PageRecord(2, "gita.pdf", "Second page sentence one. Second page sentence two."),
    ]
    chunks = semantic_chunk_pages(pages, DummyEmbedder(), min_chunk_chars=10, max_chunk_chars=500)
    assert all(c.page_number in {1, 2} for c in chunks)
    p1_chunks = [c for c in chunks if c.page_number == 1]
    p2_chunks = [c for c in chunks if c.page_number == 2]
    assert p1_chunks and p2_chunks
    assert all("Second page" not in c.text for c in p1_chunks)
    assert all("First page" not in c.text for c in p2_chunks)


def test_rrf_fusion_math_and_tie_breaking():
    chunk_map = {
        "p0001_c001": Chunk("p0001_c001", 1, "gita.pdf", 1, "alpha"),
        "p0002_c001": Chunk("p0002_c001", 2, "gita.pdf", 1, "beta"),
        "p0003_c001": Chunk("p0003_c001", 3, "gita.pdf", 1, "gamma"),
        "p0004_c001": Chunk("p0004_c001", 4, "gita.pdf", 1, "delta"),
    }
    dense = ["p0001_c001", "p0002_c001", "p0003_c001"]
    bm25 = ["p0002_c001", "p0004_c001"]

    res = fuse_rrf(dense, bm25, chunk_map, rrf_k=60, top_k=3)
    assert len(res) == 3
    # p0002_c001 is rank 2 in dense and rank 1 in bm25 -> highest RRF
    assert res[0].chunk_id == "p0002_c001"
    expected_score = (1.0 / 62.0) + (1.0 / 61.0)
    assert abs(res[0].rrf_score - expected_score) < 1e-9
    assert res[0].dense_rank == 2
    assert res[0].bm25_rank == 1


def test_citation_validation_and_payload():
    chunks = [
        RetrievedChunk(1, "p0002_c001", 2, "gita.pdf", "Duty without attachment."),
        RetrievedChunk(2, "p0005_c001", 5, "gita.pdf", "The soul is eternal."),
    ]
    payload = build_context_payload("What is duty?", chunks)
    assert "p0002_c001" in payload and "What is duty?" in payload

    cited = extract_cited_pages("Krishna teaches duty [Page 2] and also mentions [Page 99].")
    valid, invalid = validate_citations(cited, [2, 5])
    assert valid == [2]
    assert invalid == [99]


def test_evaluator_helpers():
    assert parse_expected_pages("2; 14, 15") == {2, 14, 15}
    assert parse_bool("true") is True
    assert parse_bool("false") is False

    retrieved = [
        RetrievedChunk(1, "p0001_c001", 1, "gita.pdf", "a"),
        RetrievedChunk(2, "p0004_c001", 4, "gita.pdf", "b"),
        RetrievedChunk(3, "p0007_c001", 7, "gita.pdf", "c"),
    ]
    hit, rr = compute_hit_and_rr(retrieved, {4, 7})
    assert hit == 1.0
    assert abs(rr - 0.5) < 1e-9

    miss_hit, miss_rr = compute_hit_and_rr(retrieved, {10})
    assert miss_hit == 0.0
    assert miss_rr == 0.0
