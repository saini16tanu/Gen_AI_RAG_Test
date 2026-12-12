"""Step 5: Persistent cosine ChromaDB vector store with safe rebuilds."""

import hashlib
import json
from pathlib import Path
from typing import Dict, List

import chromadb
import numpy as np

from src.chunker import Chunk
from src.logging_utils import print_banner


class VectorStore:
    """Manages a persistent cosine ChromaDB collection."""

    def __init__(self, persist_dir: Path, collection_name: str) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))

    def _get_existing_names(self) -> List[str]:
        collections = self.client.list_collections()
        return [c.name if hasattr(c, "name") else str(c) for c in collections]

    def build_index(
        self,
        chunks: List[Chunk],
        embeddings: np.ndarray,
        signature: Dict[str, object],
    ) -> chromadb.Collection:
        """Safely rebuild the collection from scratch so no stale chunks remain."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )
        if not chunks:
            raise ValueError("Cannot build vector store with 0 chunks.")

        if self.collection_name in self._get_existing_names():
            self.client.delete_collection(name=self.collection_name)

        sig_hash = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
        collection = self.client.create_collection(
            name=self.collection_name,
            metadata={
                "hnsw:space": "cosine",
                "config_signature": sig_hash,
            },
        )

        # Insert in batches to stay well within ChromaDB batch limits
        batch_size = 200
        for start in range(0, len(chunks), batch_size):
            end = start + batch_size
            batch_chunks = chunks[start:end]
            batch_vecs = embeddings[start:end].tolist()
            collection.add(
                ids=[c.chunk_id for c in batch_chunks],
                embeddings=batch_vecs,
                documents=[c.text for c in batch_chunks],
                metadatas=[
                    {
                        "page_number": c.page_number,
                        "source_file": c.source_file,
                        "chunk_index": c.chunk_index,
                    }
                    for c in batch_chunks
                ],
            )

        stored_count = collection.count()
        if stored_count != len(chunks):
            raise RuntimeError(
                f"Vector store count mismatch: expected {len(chunks)}, got {stored_count}."
            )

        print_banner("STEP 5 · VECTOR STORE")
        print(f"Persist Directory     : {self.persist_dir}")
        print(f"Collection Name       : {self.collection_name}")
        print(f"Stored Count          : {stored_count} (verified == {len(chunks)})")
        print(f"Distance Metric       : cosine (hnsw:space=cosine)")
        print(f"Index Signature       : {sig_hash}")

        return collection

    def load_collection(self) -> chromadb.Collection:
        """Load an existing persisted collection for querying."""
        if self.collection_name not in self._get_existing_names():
            raise RuntimeError(
                f"ChromaDB collection '{self.collection_name}' not found in '{self.persist_dir}'. "
                "Run 'python main.py build' or 'python main.py demo' first."
            )
        collection = self.client.get_collection(name=self.collection_name)
        if collection.count() == 0:
            raise RuntimeError(
                f"ChromaDB collection '{self.collection_name}' is empty. Rebuild the index first."
            )
        return collection

    def load_all_chunks(self) -> List[Chunk]:
        """Load all stored chunks in deterministic order for BM25 indexing."""
        collection = self.load_collection()
        data = collection.get(include=["documents", "metadatas"])
        chunks: List[Chunk] = []
        for cid, doc, meta in zip(data["ids"], data["documents"], data["metadatas"]):
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    page_number=int(meta["page_number"]),
                    source_file=str(meta.get("source_file", "")),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    text=doc,
                )
            )
        chunks.sort(key=lambda c: (c.page_number, c.chunk_index, c.chunk_id))
        return chunks
