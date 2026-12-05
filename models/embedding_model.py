"""Embedding model wrapper for Phase 2 — Personalization and memory."""
from __future__ import annotations

import hashlib
import re
from typing import Optional

import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9_]+")


class EmbeddingModel:
    """Generates normalized vector embeddings locally (hash-ngram or HF transformer)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        backend: str = "local",
        dim: int = 384,
    ) -> None:
        self.model_name = model_name
        self.backend = backend
        self.dim = dim
        self._tokenizer = None
        self._model = None

    def _embed_local_single(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        lowered = text.lower().strip()
        if not lowered:
            return vec

        tokens = TOKEN_RE.findall(lowered)
        # Word unigrams (weight 2.0) + bigrams (weight 1.5) + char 3-grams (weight 0.5)
        features: list[tuple[str, float]] = [(tok, 2.0) for tok in tokens]
        for idx in range(len(tokens) - 1):
            features.append((f"{tokens[idx]}__{tokens[idx + 1]}", 1.5))

        padded = f" {lowered} "
        for idx in range(max(0, len(padded) - 2)):
            features.append((f"c:{padded[idx:idx + 3]}", 0.5))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            raw = int.from_bytes(digest, "little")
            bucket = raw % self.dim
            sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
            vec[bucket] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def _load_hf_model(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        from transformers import AutoModel, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(self.model_name)
        self._model.eval()

    def _embed_hf_batch(self, texts: list[str]) -> list[list[float]]:
        import torch

        self._load_hf_model()
        encoded = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        with torch.inference_mode():
            outputs = self._model(**encoded)
            mask = encoded["attention_mask"].unsqueeze(-1).float()
            pooled = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(
                dim=1
            ).clamp(min=1e-9)
            normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
        return normalized.cpu().tolist()

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of strings into unit-norm float vectors."""
        if not texts:
            return []
        if self.backend == "hf":
            return self._embed_hf_batch(texts)
        return [self._embed_local_single(text).tolist() for text in texts]

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        return self.embed([text])[0]
