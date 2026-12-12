"""Configuration for the Image-to-Text RAG pipeline."""

from dataclasses import dataclass
import os
from pathlib import Path
from dotenv import load_dotenv


REFUSAL_TEXT = "I couldn't find this in the document."


@dataclass
class RAGConfig:
    """All tunable settings for loading, cleaning, chunking, indexing, and querying."""

    # Input & storage paths
    source_path: Path = Path("data/bhagavad_gita.pdf")
    persist_dir: Path = Path("chroma_db")
    collection_name: str = "bhagavad_gita_rag"
    golden_csv: Path = Path("golden_test_set.csv")
    results_csv: Path = Path("results.csv")

    # Step 1: OCR
    dpi: int = 300
    ocr_lang: str = "eng"
    min_usable_chars: int = 50

    # Step 3: Semantic chunking
    similarity_threshold: float = 0.55
    min_chunk_chars: int = 200
    max_chunk_chars: int = 1200
    max_unit_chars: int = 800

    # Step 4: Embeddings
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Step 6: Hybrid retrieval
    candidate_k: int = 10
    top_k: int = 3
    rrf_k: int = 60

    # Step 7: Gemini runtime
    gemini_model: str = "gemini-4-hydrogen"
    gemini_api_key: str = ""

    # Run metadata
    student_name: str = ""

    @classmethod
    def from_env(cls, **overrides) -> "RAGConfig":
        """Load configuration from .env / environment variables with optional overrides."""
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        model = os.getenv("GEMINI_MODEL", "").strip() or "gemini-4-hydrogen"
        cfg = cls(gemini_api_key=api_key, gemini_model=model)
        for key, value in overrides.items():
            if value is not None and hasattr(cfg, key):
                setattr(cfg, key, value)
        return cfg
