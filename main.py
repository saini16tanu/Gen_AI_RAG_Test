"""CLI entry point for the Image-to-Text RAG Assignment."""

import argparse
from contextlib import redirect_stdout
from datetime import datetime
import io
from pathlib import Path
import sys
import time
from typing import List, TextIO

from src.chunker import semantic_chunk_pages
from src.cleaner import clean_pages
from src.config import RAGConfig
from src.embedder import Embedder, embed_chunks
from src.evaluator import run_evaluation
from src.generator import GeminiAnswerer
from src.loader import load_and_extract
from src.logging_utils import print_banner, print_step0_run_info
from src.retriever import Retriever
from src.vector_store import VectorStore


DEFAULT_DEMO_QUESTIONS = [
    "What does Krishna teach Arjuna about performing one's duty without attachment to results?",
    "How does the Bhagavad Gita describe the nature of the soul (Atman)?",
    "What is the capital city of France and its population in 2025?",
]


class _TeeStream(io.TextIOBase):
    """Write stdout to both the terminal and a log file simultaneously."""

    def __init__(self, primary: TextIO, secondary: TextIO) -> None:
        self.primary = primary
        self.secondary = secondary

    def write(self, s: str) -> int:
        self.primary.write(s)
        self.secondary.write(s)
        return len(s)

    def flush(self) -> None:
        self.primary.flush()
        self.secondary.flush()


def _build_index_pipeline(cfg: RAGConfig, embedder: Embedder) -> tuple[Retriever, VectorStore]:
    """Run Steps 1 through 5 and return a ready Retriever."""
    pages = load_and_extract(
        source_path=cfg.source_path,
        dpi=cfg.dpi,
        ocr_lang=cfg.ocr_lang,
        min_usable_chars=cfg.min_usable_chars,
    )
    cleaned_pages, _ = clean_pages(pages)
    chunks = semantic_chunk_pages(
        pages=cleaned_pages,
        embedder=embedder,
        similarity_threshold=cfg.similarity_threshold,
        min_chunk_chars=cfg.min_chunk_chars,
        max_chunk_chars=cfg.max_chunk_chars,
        max_unit_chars=cfg.max_unit_chars,
    )
    vectors = embed_chunks(chunks, embedder)

    store = VectorStore(persist_dir=cfg.persist_dir, collection_name=cfg.collection_name)
    signature = {
        "source_path": str(cfg.source_path.resolve()),
        "dpi": cfg.dpi,
        "ocr_lang": cfg.ocr_lang,
        "embed_model": cfg.embed_model,
        "similarity_threshold": cfg.similarity_threshold,
        "min_chunk_chars": cfg.min_chunk_chars,
        "max_chunk_chars": cfg.max_chunk_chars,
    }
    collection = store.build_index(chunks, vectors, signature)

    retriever = Retriever(
        collection=collection,
        chunks=chunks,
        embedder=embedder,
        candidate_k=cfg.candidate_k,
        top_k=cfg.top_k,
        rrf_k=cfg.rrf_k,
    )
    return retriever, store


def _load_existing_retriever(cfg: RAGConfig, embedder: Embedder) -> Retriever:
    """Reuse the persisted ChromaDB collection for querying or evaluation."""
    store = VectorStore(persist_dir=cfg.persist_dir, collection_name=cfg.collection_name)
    collection = store.load_collection()
    chunks = store.load_all_chunks()
    return Retriever(
        collection=collection,
        chunks=chunks,
        embedder=embedder,
        candidate_k=cfg.candidate_k,
        top_k=cfg.top_k,
        rrf_k=cfg.rrf_k,
    )


def cmd_build(cfg: RAGConfig) -> None:
    t0 = time.perf_counter()
    print_step0_run_info(cfg, datetime.now())
    embedder = Embedder(cfg.embed_model)
    _build_index_pipeline(cfg, embedder)
    print_banner(f"BUILD COMPLETE · Elapsed: {time.perf_counter() - t0:.2f}s")


def cmd_ask(cfg: RAGConfig, question: str | None) -> None:
    embedder = Embedder(cfg.embed_model)
    retriever = _load_existing_retriever(cfg, embedder)
    answerer = GeminiAnswerer(api_key=cfg.gemini_api_key, model=cfg.gemini_model)

    if question:
        retrieved = retriever.retrieve_hybrid(question, top_k=cfg.top_k, print_log=True)
        answerer.answer_question(question, retrieved, print_log=True)
        return

    print("Interactive Q&A mode (type 'exit' or 'quit' to stop):")
    while True:
        try:
            q = input("\nQuestion> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not q or q.lower() in {"exit", "quit"}:
            break
        retrieved = retriever.retrieve_hybrid(q, top_k=cfg.top_k, print_log=True)
        answerer.answer_question(q, retrieved, print_log=True)


def cmd_evaluate(cfg: RAGConfig) -> None:
    t0 = time.perf_counter()
    print_step0_run_info(cfg, datetime.now())
    embedder = Embedder(cfg.embed_model)
    retriever = _load_existing_retriever(cfg, embedder)
    answerer = GeminiAnswerer(api_key=cfg.gemini_api_key, model=cfg.gemini_model)
    run_evaluation(
        golden_csv=cfg.golden_csv,
        results_csv=cfg.results_csv,
        retriever=retriever,
        answerer=answerer,
        embedder=embedder,
        top_k=cfg.top_k,
    )
    print_banner(f"RUN COMPLETE · Elapsed: {time.perf_counter() - t0:.2f}s")


def cmd_demo(cfg: RAGConfig, demo_questions: List[str]) -> None:
    t0 = time.perf_counter()
    print_step0_run_info(cfg, datetime.now())

    embedder = Embedder(cfg.embed_model)
    retriever, _ = _build_index_pipeline(cfg, embedder)
    answerer = GeminiAnswerer(api_key=cfg.gemini_api_key, model=cfg.gemini_model)

    for idx, q in enumerate(demo_questions, start=1):
        print(f"\n>>> Demo Question {idx}/{len(demo_questions)}")
        retrieved = retriever.retrieve_hybrid(q, top_k=cfg.top_k, print_log=True)
        answerer.answer_question(q, retrieved, print_log=True)

    run_evaluation(
        golden_csv=cfg.golden_csv,
        results_csv=cfg.results_csv,
        retriever=retriever,
        answerer=answerer,
        embedder=embedder,
        top_k=cfg.top_k,
    )

    print_banner(f"RUN COMPLETE · Elapsed: {time.perf_counter() - t0:.2f}s")


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source", type=Path, help="Path to scanned PDF or folder of page images.")
    parser.add_argument("--persist-dir", type=Path, help="ChromaDB persistence directory.")
    parser.add_argument("--collection", type=str, help="ChromaDB collection name.")
    parser.add_argument("--ocr-lang", type=str, help="Tesseract OCR language(s), e.g. eng or eng+san.")
    parser.add_argument("--embed-model", type=str, help="SentenceTransformer model ID.")
    parser.add_argument("--gemini-model", type=str, help="Gemini runtime model ID.")
    parser.add_argument("--golden-csv", type=Path, help="Path to golden_test_set.csv.")
    parser.add_argument("--results-csv", type=Path, help="Path to export results.csv.")
    parser.add_argument("--student", type=str, help="Student or team name for STEP 0.")
    parser.add_argument("--log-file", type=Path, help="Optional file to capture all terminal output.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Bhagavad Gita Image-to-Text RAG Pipeline"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_demo = subparsers.add_parser("demo", help="Run fresh end-to-end demo (Steps 0-8).")
    _add_common_args(p_demo)

    p_build = subparsers.add_parser("build", help="Build/rebuild index from source (Steps 1-5).")
    _add_common_args(p_build)

    p_ask = subparsers.add_parser("ask", help="Query the persistent index (single or interactive).")
    p_ask.add_argument("question", nargs="?", help="Question to ask (omit for interactive mode).")
    _add_common_args(p_ask)

    p_eval = subparsers.add_parser("evaluate", help="Run Step 8 evaluation on persistent index.")
    _add_common_args(p_eval)

    args = parser.parse_args()
    cfg = RAGConfig.from_env(
        source_path=args.source,
        persist_dir=args.persist_dir,
        collection_name=args.collection,
        ocr_lang=args.ocr_lang,
        embed_model=args.embed_model,
        gemini_model=args.gemini_model,
        golden_csv=args.golden_csv,
        results_csv=args.results_csv,
        student_name=args.student,
    )

    def _run() -> None:
        if args.command == "build":
            cmd_build(cfg)
        elif args.command == "ask":
            cmd_ask(cfg, args.question)
        elif args.command == "evaluate":
            cmd_evaluate(cfg)
        elif args.command == "demo":
            cmd_demo(cfg, DEFAULT_DEMO_QUESTIONS)

    if args.log_file:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        with args.log_file.open("w", encoding="utf-8") as lf:
            tee = _TeeStream(sys.stdout, lf)
            with redirect_stdout(tee):
                _run()
    else:
        _run()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
