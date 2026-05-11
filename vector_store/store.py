"""
ChromaDB wrapper — supports ONNX (local) and OpenAI embeddings.
"""

import logging
from typing import Optional

import chromadb

import config

logger = logging.getLogger(__name__)


def _embedding_fn():
    if config.EMBEDDING_PROVIDER == "openai":
        from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
        return OpenAIEmbeddingFunction(
            api_key=config.OPENAI_API_KEY,
            model_name=config.OPENAI_EMBED_MODEL,
        )
    # Default: ONNX all-MiniLM-L6-v2, no GPU / no key needed
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
    return ONNXMiniLM_L6_V2()


class VectorStore:
    def __init__(self, collection_name: str = config.COLLECTION_NAME):
        self.client = chromadb.PersistentClient(path=config.CHROMA_PERSIST_DIR)
        self.ef     = _embedding_fn()
        self.col    = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.ef,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(f"Collection '{collection_name}': {self.col.count()} chunks")

    def upsert(self, documents: list[str], metadatas: list[dict], ids: list[str]) -> None:
        self.col.upsert(documents=documents, metadatas=metadatas, ids=ids)

    def query(self, text: str, top_k: int = config.TOP_K, where: Optional[dict] = None) -> list[dict]:
        n = min(top_k, self.col.count())
        if n == 0:
            return []
        kw: dict = {"query_texts": [text], "n_results": n}
        if where:
            kw["where"] = where
        res = self.col.query(**kw)
        return [
            {"text": d, "metadata": m, "distance": dist}
            for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]

    def sources(self) -> list[str]:
        res = self.col.get(include=["metadatas"])
        return sorted({m.get("source", "unknown") for m in res["metadatas"]})

    def delete_source(self, source: str) -> None:
        self.col.delete(where={"source": source})
        logger.info(f"Deleted source='{source}'")

    def stats(self) -> dict:
        return {
            "total_chunks": self.col.count(),
            "collection":   self.col.name,
            "persist_dir":  config.CHROMA_PERSIST_DIR,
        }
