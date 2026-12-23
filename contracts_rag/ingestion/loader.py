"""
Bolivian Contracts RAG — Document ingestion loaders (.txt, .md, and optional .pdf).

Keeps PDF parsing decoupled from structure extraction: `load_text_from_path` /
`extract_text_from_bytes` produce plain UTF-8 text that feeds directly into
`StructureExtractor.extract()`.
"""

from __future__ import annotations

import io
from pathlib import Path


class UnsupportedFileError(ValueError):
    """Raised when attempting to ingest an unsupported file format."""


def _extract_pdf_bytes(data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError(
            "PDF ingestion requires pypdf. Install with: pip install -e '.[pdf]'"
        ) from exc

    reader = PdfReader(io.BytesIO(data))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    text = "\n\n".join(p for p in pages if p)
    if not text.strip():
        raise ValueError(
            "No extractable text found in PDF. Scanned image PDFs require OCR upstream."
        )
    return text


def extract_text_from_bytes(data: bytes, filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix in (".txt", ".md"):
        return data.decode("utf-8", errors="replace")
    if suffix == ".pdf":
        return _extract_pdf_bytes(data)
    raise UnsupportedFileError(
        f"Unsupported file extension {suffix!r} for {filename!r}. Supported: .txt, .md, .pdf"
    )


def load_text_from_path(path: str | Path) -> str:
    file_path = Path(path)
    return extract_text_from_bytes(file_path.read_bytes(), file_path.name)
