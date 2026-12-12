"""Step 4: Sentence-Transformers (SBERT) embedding helper."""

import time
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from src.logging_utils import print_banner


class Embedder:
    """Wrapper around SentenceTransformer for normalized cosine embeddings."""

    def __init__(self, model_id: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_id = model_id
        self.model = SentenceTransformer(model_id)
        self.dimension = int(self.model.get_sentence_embedding_dimension())

    def encode_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Encode a list of texts into L2-normalized float32 embeddings."""
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_query(self, query: str) -> List[float]:
        """Encode a single query string into a normalized embedding list."""
        vec = self.encode_texts([query])[0]
        return vec.tolist()


def embed_chunks(chunks: list, embedder: Embedder) -> np.ndarray:
    """Embed all chunks and print Step 4 summary."""
    t0 = time.perf_counter()
    texts = [c.text for c in chunks]
    vectors = embedder.encode_texts(texts)
    elapsed = time.perf_counter() - t0

    print_banner("STEP 4 · EMBED")
    print(f"Embedding Model       : {embedder.model_id}")
    print(f"Embedding Dimension   : {embedder.dimension}")
    print(f"Vector Count          : {len(vectors)}")
    print(f"Elapsed Time          : {elapsed:.2f}s")

    return vectors
