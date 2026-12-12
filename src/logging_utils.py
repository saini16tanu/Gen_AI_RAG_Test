"""Terminal output formatting helpers matching the assignment logging guide."""

from datetime import datetime
import importlib.metadata
import platform
import shutil
import subprocess
from typing import Any, Sequence


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def get_tesseract_version() -> str:
    """Return the installed Tesseract version string or a clear missing message."""
    if not shutil.which("tesseract"):
        return "NOT FOUND (install with: brew install tesseract)"
    try:
        out = subprocess.check_output(["tesseract", "--version"], stderr=subprocess.STDOUT, text=True)
        return out.splitlines()[0].strip()
    except Exception as exc:
        return f"error ({exc})"


def print_banner(title: str) -> None:
    line = "=" * 78
    print(f"\n{line}\n{title}\n{line}")


def print_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    """Print a clean plain-text table with dynamic column widths."""
    str_rows = [[str(cell) for cell in row] for row in rows]
    widths = [len(h) for h in headers]
    for row in str_rows:
        for i, cell in enumerate(row):
            if i < len(widths):
                widths[i] = max(widths[i], len(cell))

    fmt = " | ".join(f"{{:<{w}}}" for w in widths)
    sep = "-+-".join("-" * w for w in widths)
    print(fmt.format(*headers))
    print(sep)
    for row in str_rows:
        print(fmt.format(*row))


def print_step0_run_info(cfg: Any, start_time: datetime) -> None:
    """Print STEP 0 RUN INFO block."""
    print_banner("STEP 0 · RUN INFO")
    if cfg.student_name:
        print(f"Student / Team        : {cfg.student_name}")
    print(f"Document Source       : {cfg.source_path}")
    print(f"Python Version        : {platform.python_version()} ({platform.machine()})")
    print(
        "Library Versions      : "
        f"pymupdf={_pkg_version('PyMuPDF')}, "
        f"pytesseract={_pkg_version('pytesseract')}, "
        f"sentence-transformers={_pkg_version('sentence-transformers')}, "
        f"chromadb={_pkg_version('chromadb')}, "
        f"rank-bm25={_pkg_version('rank-bm25')}, "
        f"google-genai={_pkg_version('google-genai')}"
    )
    print(f"OCR Engine            : {get_tesseract_version()} (lang={cfg.ocr_lang})")
    print(f"Embedding Model       : {cfg.embed_model}")
    print(f"Gemini Answer Model   : {cfg.gemini_model}")
    print(f"Start Time            : {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
