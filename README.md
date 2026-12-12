# Bhagavad Gita Image-to-Text RAG Pipeline

A clean, modular Retrieval-Augmented Generation (RAG) pipeline built for scanned PDFs and ordered page images.

## 1. Prerequisites (macOS)

1. **Install Tesseract OCR**:
   ```bash
   brew install tesseract
   ```
   If your Bhagavad Gita edition includes Sanskrit or Hindi alongside English, install all Tesseract language packs and pass `--ocr-lang eng+san` (or `eng+hin`):
   ```bash
   brew install tesseract-lang
   ```

2. **Python 3.12 Virtual Environment**
   The system `python3` (3.14.x) is too new for some ML/vector dependencies (`chromadb`, `onnxruntime`, `torch`). Create an isolated Python 3.12 environment without touching the system Python:
   ```bash
   uv venv --python 3.12 .venv
   source .venv/bin/activate
   uv pip install -r requirements.txt
   ```

3. **Configure Gemini API Credentials**
   Copy `.env.example` to `.env` and fill in your key (never commit `.env` to Git):
   ```bash
   cp .env.example .env
   ```
   Edit `.env`:
   ```env
   GEMINI_API_KEY=your_api_key_here
   GEMINI_MODEL=gemini-4-hydrogen
   ```

## 2. Source Corpus & Golden Test Set

- Place your scanned Bhagavad Gita PDF at `data/bhagavad_gita.pdf` (or a folder of ordered page images at `data/pages/`).
- Place your grounded `golden_test_set.csv` in the project root with columns:
  `id,question,reference_answer,expected_pages,answerable`

## 3. Running the Pipeline

### Fresh End-to-End Demo (Steps 0–8)
Builds the index from scratch, runs 3 demo questions (including 1 out-of-scope), evaluates Pipeline A (Naive Dense) vs Pipeline B (Hybrid BM25 + Dense + RRF), exports `results.csv`, and saves all terminal blocks to `terminal_output.txt`:
```bash
.venv/bin/python main.py demo --source data/bhagavad_gita.pdf --log-file terminal_output.txt
```

### Ask New Questions Against the Persistent Index
Single question:
```bash
.venv/bin/python main.py ask "What does Krishna say about karma yoga?"
```
Interactive mode (for live instructor questions):
```bash
.venv/bin/python main.py ask
```

### Rebuild Index Only / Evaluate Only
```bash
.venv/bin/python main.py build --source data/bhagavad_gita.pdf
.venv/bin/python main.py evaluate
```

## 4. Live-Demo Walkthrough (For Viva)

1. **Load & Extract (`src/loader.py`)**: PyMuPDF renders each PDF page at 300 DPI and passes it to Tesseract OCR, keeping 1-based page numbers and source filenames.
2. **Clean (`src/cleaner.py`)**: Normalizes Unicode (`NFKC`), removes repeated edge headers/footers, standalone page numbers, and scan boilerplate while preserving verse numbers (e.g. `2.47`).
3. **Semantic Chunk (`src/chunker.py`)**: Splits each page into sentences/verse units (never crossing page boundaries), computes SBERT cosine similarity between neighbours, and splits when similarity drops below threshold while respecting min/max character limits.
4. **Embed & Store (`src/embedder.py`, `src/vector_store.py`)**: Embeds chunks with `sentence-transformers/all-MiniLM-L6-v2` and stores them in a persistent cosine ChromaDB collection with safe rebuilds.
5. **Hybrid Retrieve (`src/retriever.py`)**: Combines ChromaDB dense cosine search and `BM25Okapi` lexical search using Reciprocal Rank Fusion (`1 / (60 + rank)`) with deterministic tie-breaking, returning top 3 chunks.
6. **Grounded Answer (`src/generator.py`)**: Sends only the top 3 chunks to Gemini (`google-genai` SDK) with strict citation instructions (`[Page X]`) and exact refusal (`"I couldn't find this in the document."`) when unsupported.
7. **Evaluate (`src/evaluator.py`)**: Compares Naive Dense (`K=3`) vs Hybrid RRF (`K=3`) on `golden_test_set.csv` using Hit Rate@3, MRR@3, Answer Correctness, Faithfulness, Refusal Rate, and Latency.
