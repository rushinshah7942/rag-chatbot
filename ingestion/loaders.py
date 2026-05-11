"""
File loaders for PDF, Markdown, plain text, and DOCX.
Each returns a list of Page objects ready for the ingestion pipeline.
"""

import logging
from pathlib import Path
from typing import Optional

from ingestion.scraper import Page

logger = logging.getLogger(__name__)


def load_file(path: str | Path, source_label: str = "") -> list[Page]:
    path = Path(path)
    label = source_label or f"file:{path.name}"
    ext = path.suffix.lower()

    if ext == ".pdf":
        return _load_pdf(path, label)
    elif ext in (".txt", ".md", ".mdx", ".rst", ".text"):
        return _load_text(path, label)
    elif ext in (".docx", ".doc"):
        return _load_docx(path, label)
    else:
        logger.warning(f"Unsupported file type: {ext}")
        return []


def load_uploaded_bytes(name: str, data: bytes, source_label: str = "") -> list[Page]:
    """For Streamlit st.file_uploader — receives raw bytes."""
    import tempfile, os
    suffix = Path(name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        return load_file(tmp_path, source_label=source_label or name)
    finally:
        os.unlink(tmp_path)


def load_directory(dir_path: str, source_label: str = "") -> list[Page]:
    root = Path(dir_path)
    pages: list[Page] = []
    for f in root.rglob("*"):
        if f.suffix.lower() in (".pdf", ".txt", ".md", ".mdx", ".rst", ".docx"):
            pages.extend(load_file(f, source_label=source_label or f"dir:{root.name}"))
    logger.info(f"Loaded {len(pages)} files from {dir_path}")
    return pages


# ── private helpers ──────────────────────────────────────────────────────────

def _meta(path: Path, label: str) -> dict:
    return {
        "url": str(path.resolve()),
        "title": path.stem,
        "section": path.parent.name,
        "source": label,
    }


def _load_text(path: Path, label: str) -> list[Page]:
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return []
    return [Page(url=str(path.resolve()), title=path.stem, text=text,
                 section=path.parent.name, source_label=label, metadata=_meta(path, label))]


def _load_pdf(path: Path, label: str) -> list[Page]:
    try:
        import pypdf
        reader = pypdf.PdfReader(str(path))
        pages_out: list[Page] = []
        for i, pg in enumerate(reader.pages):
            text = (pg.extract_text() or "").strip()
            if len(text) > 80:
                meta = {**_meta(path, label), "page_number": i + 1}
                pages_out.append(Page(
                    url=f"{path.resolve()}#page{i+1}",
                    title=f"{path.stem} (p{i+1})",
                    text=text,
                    section=path.parent.name,
                    source_label=label,
                    metadata=meta,
                ))
        return pages_out
    except ImportError:
        logger.error("pypdf not installed. Run: pip install pypdf")
        return []


def _load_docx(path: Path, label: str) -> list[Page]:
    try:
        import docx
        doc = docx.Document(str(path))
        text = "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
        if not text:
            return []
        return [Page(url=str(path.resolve()), title=path.stem, text=text,
                     section=path.parent.name, source_label=label, metadata=_meta(path, label))]
    except ImportError:
        logger.error("python-docx not installed. Run: pip install python-docx")
        return []
