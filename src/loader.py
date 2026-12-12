"""Step 1: Load scanned PDF (at 300 DPI) or ordered page images and run Tesseract OCR."""

from dataclasses import dataclass
import io
from pathlib import Path
import re
import shutil
import subprocess
from typing import List

import pymupdf
from PIL import Image
import pytesseract

from src.logging_utils import print_banner


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


@dataclass
class PageRecord:
    """Extracted text and metadata for a single 1-based page."""

    page_number: int
    source_file: str
    text: str
    native_chars: int = 0
    ocr_chars: int = 0
    image_count: int = 0


def _natural_sort_key(path: Path) -> List[object]:
    """Sort filenames naturally so page_2.png comes before page_10.png."""
    parts = re.split(r"(\d+)", path.name.lower())
    return [int(p) if p.isdigit() else p for p in parts]


def _verify_tesseract(ocr_lang: str) -> None:
    """Ensure Tesseract binary and requested language packs are available."""
    if not shutil.which("tesseract"):
        raise RuntimeError(
            "Tesseract OCR binary not found on PATH. "
            "Install it on macOS with: brew install tesseract"
        )
    try:
        output = subprocess.check_output(
            ["tesseract", "--list-langs"], stderr=subprocess.STDOUT, text=True
        )
        installed = {line.strip() for line in output.splitlines()[1:] if line.strip()}
        requested = {lang.strip() for lang in ocr_lang.split("+") if lang.strip()}
        missing = requested - installed
        if missing:
            raise RuntimeError(
                f"Tesseract language pack(s) missing: {', '.join(sorted(missing))}. "
                f"Installed: {', '.join(sorted(installed))}. "
                "Install all languages on macOS with: brew install tesseract-lang"
            )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Failed to query Tesseract languages: {exc.output}") from exc


def load_and_extract(
    source_path: Path,
    dpi: int = 300,
    ocr_lang: str = "eng",
    min_usable_chars: int = 50,
) -> List[PageRecord]:
    """Render PDF pages at 300 DPI or load ordered page images and run Tesseract OCR."""
    source_path = Path(source_path)
    if not source_path.exists():
        raise FileNotFoundError(
            f"Source corpus not found at '{source_path}'. "
            "Place your Bhagavad Gita scanned PDF or folder of page images there, "
            "or pass --source <path>."
        )

    _verify_tesseract(ocr_lang)

    pages: List[PageRecord] = []
    total_native_chars = 0
    total_ocr_chars = 0
    total_images = 0

    if source_path.is_dir():
        image_files = sorted(
            [p for p in source_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS],
            key=_natural_sort_key,
        )
        if not image_files:
            raise ValueError(
                f"Directory '{source_path}' contains no supported image files "
                f"({', '.join(sorted(IMAGE_EXTENSIONS))})."
            )
        ocr_method = f"Tesseract OCR on ordered images (lang={ocr_lang})"
        for idx, img_path in enumerate(image_files, start=1):
            with Image.open(img_path) as img:
                rgb = img.convert("RGB")
                ocr_text = pytesseract.image_to_string(rgb, lang=ocr_lang)
            ocr_len = len(ocr_text)
            total_ocr_chars += ocr_len
            total_images += 1
            pages.append(
                PageRecord(
                    page_number=idx,
                    source_file=img_path.name,
                    text=ocr_text,
                    native_chars=0,
                    ocr_chars=ocr_len,
                    image_count=1,
                )
            )
    elif source_path.suffix.lower() == ".pdf":
        ocr_method = f"PyMuPDF {dpi} DPI render + Tesseract OCR (lang={ocr_lang})"
        with pymupdf.open(source_path) as doc:
            if len(doc) == 0:
                raise ValueError(f"PDF '{source_path}' has 0 pages.")
            for idx in range(len(doc)):
                page = doc[idx]
                native_text = page.get_text("text") or ""
                native_len = len(native_text)
                img_count = len(page.get_images())

                pix = page.get_pixmap(dpi=dpi)
                img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
                ocr_text = pytesseract.image_to_string(img, lang=ocr_lang)
                ocr_len = len(ocr_text)

                total_native_chars += native_len
                total_ocr_chars += ocr_len
                total_images += img_count

                pages.append(
                    PageRecord(
                        page_number=idx + 1,
                        source_file=source_path.name,
                        text=ocr_text,
                        native_chars=native_len,
                        ocr_chars=ocr_len,
                        image_count=img_count,
                    )
                )
    else:
        raise ValueError(
            f"Unsupported source '{source_path}'. Provide a .pdf file or a directory of page images."
        )

    if total_ocr_chars < min_usable_chars:
        empty_pages = [p.page_number for p in pages if not p.text.strip()]
        raise RuntimeError(
            f"OCR extracted only {total_ocr_chars} characters (below minimum {min_usable_chars}). "
            f"Empty pages: {empty_pages[:10]}. "
            "Check that the PDF/images are legible, not blank, and that --ocr-lang matches the document."
        )

    print_banner("STEP 1 · LOAD & EXTRACT (IMAGE TO TEXT)")
    print(f"Source                : {source_path}")
    print(f"Page Count            : {len(pages)}")
    print(f"Native Text Chars     : {total_native_chars:,}")
    print(f"Embedded/Page Images  : {total_images:,}")
    print(f"OCR Characters        : {total_ocr_chars:,}")
    print(f"OCR Method            : {ocr_method}")
    print(f"Total Extracted Chars : {total_ocr_chars:,}")

    return pages
