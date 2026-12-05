"""RAG retriever for querying indexed personal & workspace documents (Phase 2 & 4)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from config import DOCUMENTS_DIR
from memory.vector_store import VectorStore
from models.embedding_model import EmbeddingModel
from rag.embeddings import RAGEmbeddings


class Retriever:
    """Retrieves top-k relevant document chunks for a query."""

    def __init__(
        self,
        embedding_model: Optional[EmbeddingModel] = None,
        vector_store: Optional[VectorStore] = None,
        top_k: int = 4,
    ) -> None:
        self.embedding_model = embedding_model or EmbeddingModel()
        self.vector_store = vector_store or VectorStore()
        self.top_k = top_k
        self.indexer = RAGEmbeddings(
            embedding_model=self.embedding_model,
            vector_store=self.vector_store,
        )

    def ensure_indexed(self, documents_dir: Path | str = DOCUMENTS_DIR) -> int:
        """Index documents_dir if the vector store is currently empty."""
        if self.vector_store.count == 0:
            return self.indexer.index_path(documents_dir)
        return 0

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        min_score: float = 0.05,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant document chunks above min_score."""
        if self.vector_store.count == 0:
            return []
        k = self.top_k if top_k is None else top_k
        query_vec = self.embedding_model.embed_query(query)
        hits = self.vector_store.search(query_vec, top_k=k)
        return [hit for hit in hits if hit["score"] >= min_score]

    def format_context(self, hits: list[dict[str, Any]]) -> str:
        """Format retrieved chunks into a concise prompt block."""
        if not hits:
            return ""
        lines = ["Relevant knowledge base excerpts:"]
        for idx, hit in enumerate(hits, start=1):
            meta = hit.get("metadata", {})
            filename = meta.get("filename", meta.get("source", "document"))
            page = f" (p.{meta['page']})" if "page" in meta else ""
            lines.append(f"[{idx}] {filename}{page}: {hit['text']}")
        return "\n".join(lines)
