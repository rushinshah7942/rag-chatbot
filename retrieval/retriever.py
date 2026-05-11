from dataclasses import dataclass
from typing import Optional

import config
from vector_store.store import VectorStore


@dataclass
class Chunk:
    text: str
    url: str
    title: str
    section: str
    source: str
    score: float   # 0–1, higher = more relevant


class Retriever:
    def __init__(self, store: Optional[VectorStore] = None):
        self.store = store or VectorStore()

    def retrieve(self, query: str, top_k: int = config.TOP_K, source: Optional[str] = None) -> list[Chunk]:
        where = {"source": source} if source else None
        hits  = self.store.query(query, top_k=top_k, where=where)
        chunks = [
            Chunk(
                text   = h["text"],
                url    = h["metadata"].get("url", ""),
                title  = h["metadata"].get("title", ""),
                section= h["metadata"].get("section", ""),
                source = h["metadata"].get("source", ""),
                score  = round(1.0 - h["distance"], 4),
            )
            for h in hits
        ]
        return sorted(chunks, key=lambda c: c.score, reverse=True)
