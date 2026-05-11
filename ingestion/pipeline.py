"""
Ingestion pipeline: chunk → embed → upsert into ChromaDB.
"""

import hashlib
import logging
import re

import config
from ingestion.scraper import Page
from vector_store.store import VectorStore

logger = logging.getLogger(__name__)


class Chunker:
    def __init__(self, chunk_size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP):
        self.chunk_size = chunk_size
        self.overlap    = overlap

    def chunk(self, text: str) -> list[str]:
        paragraphs = re.split(r"\n{2,}", text.strip())
        chunks: list[str] = []
        current: list[str] = []
        current_len = 0

        for para in paragraphs:
            words = para.split()
            if not words:
                continue
            if current_len + len(words) > self.chunk_size and current:
                chunks.append(" ".join(current))
                # carry overlap
                overlap_words: list[str] = []
                for c in reversed(current):
                    overlap_words = c.split() + overlap_words
                    if len(overlap_words) >= self.overlap:
                        break
                carry = " ".join(overlap_words[-self.overlap:]) if overlap_words else ""
                current = [carry] if carry else []
                current_len = len(carry.split()) if carry else 0

            current.append(para)
            current_len += len(words)

        if current:
            chunks.append(" ".join(current))

        return [c for c in chunks if len(c.strip()) > 40]


class IngestionPipeline:
    def __init__(self, collection_name: str = config.COLLECTION_NAME):
        self.store   = VectorStore(collection_name=collection_name)
        self.chunker = Chunker()

    def ingest(self, pages: list[Page], batch_size: int = 50) -> int:
        documents: list[str] = []
        metadatas: list[dict] = []
        ids: list[str]        = []

        for page in pages:
            for i, chunk in enumerate(self.chunker.chunk(page.text)):
                uid = _make_id(page.url, i)
                documents.append(chunk)
                metadatas.append({**page.metadata, "chunk_index": i})
                ids.append(uid)

        total = 0
        for start in range(0, len(documents), batch_size):
            self.store.upsert(
                documents[start:start + batch_size],
                metadatas [start:start + batch_size],
                ids       [start:start + batch_size],
            )
            total += len(documents[start:start + batch_size])

        logger.info(f"Stored {total} chunks from {len(pages)} pages")
        return total

    def stats(self) -> dict:
        return self.store.stats()


def _make_id(url: str, index: int) -> str:
    h = hashlib.md5(url.encode()).hexdigest()[:10]
    slug = re.sub(r"[^a-zA-Z0-9_-]", "_", url)[:70]
    return f"{slug}_{h}_{index}"
