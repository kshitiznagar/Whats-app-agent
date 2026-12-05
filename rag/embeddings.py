"""RAG embedding and indexing pipeline (Phase 2)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from config import DOCUMENTS_DIR
from memory.vector_store import VectorStore
from models.embedding_model import EmbeddingModel
from rag.document_loader import DocumentChunk, DocumentLoader


class RAGEmbeddings:
    """Chunks, embeds, and indexes documents into VectorStore."""

    def __init__(
        self,
        embedding_model: Optional[EmbeddingModel] = None,
        vector_store: Optional[VectorStore] = None,
        loader: Optional[DocumentLoader] = None,
    ) -> None:
        self.embedding_model = embedding_model or EmbeddingModel()
        self.vector_store = vector_store or VectorStore()
        self.loader = loader or DocumentLoader()

    def index_documents(
        self,
        chunks: list[str],
        metadatas: Optional[list[dict]] = None,
    ) -> int:
        """Index pre-split text chunks directly into the vector store."""
        if not chunks:
            return 0
        vectors = self.embedding_model.embed(chunks)
        self.vector_store.add_items(chunks, vectors, metadatas=metadatas)
        return len(chunks)

    def index_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Index DocumentChunk objects, replacing prior chunks for each source."""
        if not chunks:
            return 0
        sources = {
            c.metadata.get("source")
            for c in chunks
            if c.metadata.get("source")
        }
        for src in sources:
            self.vector_store.delete_by_source(str(src))

        texts = [c.text for c in chunks]
        metas = [c.metadata for c in chunks]
        return self.index_documents(texts, metadatas=metas)

    def index_path(self, path: str | Path = DOCUMENTS_DIR) -> int:
        """Load and index a file or directory of documents."""
        chunks = self.loader.load_chunks(path)
        return self.index_chunks(chunks)
