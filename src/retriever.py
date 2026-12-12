"""Step 6: Hybrid retrieval (BM25 + Dense Cosine + Reciprocal Rank Fusion) and Naive Dense baseline."""

from dataclasses import dataclass
import re
from typing import Dict, List, Optional

import chromadb
from rank_bm25 import BM25Okapi

from src.chunker import Chunk
from src.embedder import Embedder
from src.logging_utils import print_banner, print_table


TOKEN_RE = re.compile(r"[a-zA-Z0-9\u0900-\u097F]+")


def tokenize(text: str) -> List[str]:
    """Simple Unicode-friendly tokenizer for BM25 (supports English + Devanagari)."""
    return TOKEN_RE.findall(text.lower())


@dataclass
class RetrievedChunk:
    """A retrieved chunk with its ranking details."""

    rank: int
    chunk_id: str
    page_number: int
    source_file: str
    text: str
    dense_rank: Optional[int] = None
    bm25_rank: Optional[int] = None
    rrf_score: float = 0.0
    dense_distance: Optional[float] = None


def fuse_rrf(
    dense_ids: List[str],
    bm25_ids: List[str],
    chunk_map: Dict[str, Chunk],
    rrf_k: int = 60,
    top_k: int = 3,
) -> List[RetrievedChunk]:
    """Fuse 1-based dense and BM25 rankings using Reciprocal Rank Fusion."""
    dense_rank_map = {cid: idx + 1 for idx, cid in enumerate(dense_ids)}
    bm25_rank_map = {cid: idx + 1 for idx, cid in enumerate(bm25_ids)}

    candidate_ids = set(dense_rank_map.keys()) | set(bm25_rank_map.keys())
    scored = []
    for cid in candidate_ids:
        d_rank = dense_rank_map.get(cid)
        b_rank = bm25_rank_map.get(cid)
        score = (1.0 / (rrf_k + d_rank) if d_rank is not None else 0.0) + (
            1.0 / (rrf_k + b_rank) if b_rank is not None else 0.0
        )
        best_rank = min(r for r in (d_rank, b_rank) if r is not None)
        chunk = chunk_map[cid]
        # Deterministic tie-breaking: highest RRF, best individual rank, lowest page, lowest ID
        scored.append((-score, best_rank, chunk.page_number, cid, score, d_rank, b_rank, chunk))

    scored.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

    results: List[RetrievedChunk] = []
    for final_rank, item in enumerate(scored[:top_k], start=1):
        _, _, _, cid, score, d_rank, b_rank, chunk = item
        results.append(
            RetrievedChunk(
                rank=final_rank,
                chunk_id=cid,
                page_number=chunk.page_number,
                source_file=chunk.source_file,
                text=chunk.text,
                dense_rank=d_rank,
                bm25_rank=b_rank,
                rrf_score=score,
            )
        )
    return results


class Retriever:
    """Provides both Naive Dense retrieval (Pipeline A) and Hybrid RRF retrieval (Pipeline B)."""

    def __init__(
        self,
        collection: chromadb.Collection,
        chunks: List[Chunk],
        embedder: Embedder,
        candidate_k: int = 10,
        top_k: int = 3,
        rrf_k: int = 60,
    ) -> None:
        self.collection = collection
        self.chunks = chunks
        self.chunk_map = {c.chunk_id: c for c in chunks}
        self.embedder = embedder
        self.candidate_k = candidate_k
        self.top_k = top_k
        self.rrf_k = rrf_k

        tokenized_corpus = [tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def retrieve_naive_dense(self, query: str, top_k: Optional[int] = None) -> List[RetrievedChunk]:
        """Pipeline A: Plain top-K dense cosine search from ChromaDB."""
        k = min(top_k or self.top_k, len(self.chunks))
        q_vec = self.embedder.encode_query(query)
        res = self.collection.query(
            query_embeddings=[q_vec],
            n_results=k,
            include=["distances"],
        )
        ids = res["ids"][0]
        dists = res["distances"][0]

        results: List[RetrievedChunk] = []
        for rank, (cid, dist) in enumerate(zip(ids, dists), start=1):
            chunk = self.chunk_map[cid]
            results.append(
                RetrievedChunk(
                    rank=rank,
                    chunk_id=cid,
                    page_number=chunk.page_number,
                    source_file=chunk.source_file,
                    text=chunk.text,
                    dense_rank=rank,
                    bm25_rank=None,
                    rrf_score=0.0,
                    dense_distance=float(dist),
                )
            )
        return results

    def retrieve_hybrid(
        self,
        query: str,
        top_k: Optional[int] = None,
        print_log: bool = False,
    ) -> List[RetrievedChunk]:
        """Pipeline B: BM25 + Dense Cosine + Reciprocal Rank Fusion."""
        final_k = min(top_k or self.top_k, len(self.chunks))
        pool_k = min(self.candidate_k, len(self.chunks))

        # 1. Dense candidates
        q_vec = self.embedder.encode_query(query)
        dense_res = self.collection.query(
            query_embeddings=[q_vec],
            n_results=pool_k,
        )
        dense_ids = dense_res["ids"][0]

        # 2. BM25 candidates (deterministic tie-break on chunk index order)
        q_tokens = tokenize(query)
        scores = self.bm25.get_scores(q_tokens)
        ranked_indices = sorted(
            range(len(self.chunks)),
            key=lambda idx: (-float(scores[idx]), self.chunks[idx].page_number, self.chunks[idx].chunk_id),
        )
        bm25_ids = [self.chunks[idx].chunk_id for idx in ranked_indices[:pool_k] if scores[idx] > 0]

        results = fuse_rrf(
            dense_ids=dense_ids,
            bm25_ids=bm25_ids,
            chunk_map=self.chunk_map,
            rrf_k=self.rrf_k,
            top_k=final_k,
        )

        if print_log:
            print_banner("STEP 6 · RETRIEVE (HYBRID SEARCH + RRF)")
            print(f"Query                 : {query}")
            print(f"Candidate Pool (each) : {pool_k} | RRF k={self.rrf_k} | Final Top K={final_k}")
            rows = [
                [
                    r.rank,
                    r.chunk_id,
                    r.page_number,
                    r.dense_rank if r.dense_rank is not None else "-",
                    r.bm25_rank if r.bm25_rank is not None else "-",
                    f"{r.rrf_score:.6f}",
                ]
                for r in results
            ]
            print_table(["Rank", "Chunk ID", "Page", "Dense Rank", "BM25 Rank", "RRF Score"], rows)

        return results
