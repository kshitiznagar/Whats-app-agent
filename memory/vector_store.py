"""Persistent NumPy + JSON cosine-similarity vector store (Phase 2)."""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Optional

import numpy as np

from config import VECTOR_DB_DIR


class VectorStore:
    """Stores embeddings and document metadata on disk and supports fast cosine search."""

    def __init__(self, store_dir: Path | str = VECTOR_DB_DIR) -> None:
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self._vectors_path = self.store_dir / "vectors.npy"
        self._meta_path = self.store_dir / "metadata.json"
        self._vectors: Optional[np.ndarray] = None
        self._records: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if self._meta_path.exists():
            self._records = json.loads(self._meta_path.read_text(encoding="utf-8"))
        else:
            self._records = []

        if self._vectors_path.exists() and self._records:
            loaded = np.load(self._vectors_path)
            if loaded.ndim == 2 and len(loaded) == len(self._records):
                self._vectors = loaded.astype(np.float32)
                return

        self._vectors = None
        if not self._records:
            self._records = []

    def _save(self) -> None:
        self._meta_path.write_text(
            json.dumps(self._records, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if self._vectors is not None and len(self._records) > 0:
            np.save(self._vectors_path, self._vectors.astype(np.float32))
        elif self._vectors_path.exists():
            self._vectors_path.unlink()

    @property
    def count(self) -> int:
        return len(self._records)

    def add_items(
        self,
        texts: list[str],
        embeddings: list[list[float]],
        metadatas: Optional[list[dict[str, Any]]] = None,
    ) -> list[str]:
        """Add texts, their vectors, and optional metadata dictionaries."""
        if len(texts) != len(embeddings):
            raise ValueError("texts and embeddings must have the same length")
        if not texts:
            return []

        metas = metadatas or [{} for _ in texts]
        new_matrix = np.asarray(embeddings, dtype=np.float32)
        norms = np.linalg.norm(new_matrix, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        new_matrix = new_matrix / norms

        ids: list[str] = []
        for idx, text in enumerate(texts):
            item_id = str(uuid.uuid4())
            ids.append(item_id)
            self._records.append(
                {
                    "id": item_id,
                    "text": text,
                    "metadata": dict(metas[idx]),
                }
            )

        if self._vectors is None or len(self._vectors) == 0:
            self._vectors = new_matrix
        else:
            self._vectors = np.vstack([self._vectors, new_matrix])

        self._save()
        return ids

    def delete_by_source(self, source: str) -> int:
        """Remove all entries matching metadata['source'] == source."""
        if not self._records:
            return 0
        keep_indices = [
            idx
            for idx, rec in enumerate(self._records)
            if rec.get("metadata", {}).get("source") != source
        ]
        removed = len(self._records) - len(keep_indices)
        if removed == 0:
            return 0

        self._records = [self._records[idx] for idx in keep_indices]
        if self._vectors is not None and keep_indices:
            self._vectors = self._vectors[keep_indices]
        else:
            self._vectors = None
        self._save()
        return removed

    def clear(self) -> None:
        """Clear all stored vectors and metadata."""
        self._records = []
        self._vectors = None
        self._save()

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        filter_metadata: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        """Return top_k records ranked by cosine similarity."""
        if self._vectors is None or not self._records or top_k <= 0:
            return []

        query_vec = np.asarray(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(query_vec))
        if q_norm == 0:
            return []
        query_vec = query_vec / q_norm

        if self._vectors.shape[1] != query_vec.shape[0]:
            raise ValueError(
                f"Embedding dimension mismatch: store={self._vectors.shape[1]}, query={query_vec.shape[0]}"
            )

        scores = self._vectors @ query_vec
        ranked_indices = np.argsort(scores)[::-1]

        results: list[dict[str, Any]] = []
        for idx in ranked_indices:
            rec = self._records[int(idx)]
            if filter_metadata:
                meta = rec.get("metadata", {})
                if not all(meta.get(k) == v for k, v in filter_metadata.items()):
                    continue
            results.append(
                {
                    "id": rec["id"],
                    "text": rec["text"],
                    "metadata": rec.get("metadata", {}),
                    "score": float(scores[int(idx)]),
                }
            )
            if len(results) >= top_k:
                break
        return results
