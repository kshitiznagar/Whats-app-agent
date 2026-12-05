"""Document loader and text chunker for RAG ingestion (Phase 2 & 5)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".csv", ".json", ".pdf"}


@dataclass
class DocumentChunk:
    """Represents a chunk of text extracted from a local document."""

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def chunk_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[str]:
    """Split text into overlapping character windows on clean whitespace boundaries."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - chunk_overlap)
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        if end < len(cleaned):
            space_idx = cleaned.rfind(" ", start, end)
            if space_idx > start + chunk_size // 3:
                end = space_idx
        segment = cleaned[start:end].strip()
        if segment:
            chunks.append(segment)
        if end >= len(cleaned):
            break
        start = max(end - chunk_overlap, start + step)
    return chunks


class DocumentLoader:
    """Loads TXT, Markdown, CSV, JSON, and PDF documents into chunked segments."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 80) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _read_pdf_pages(self, file_path: Path) -> list[tuple[int, str]]:
        from pypdf import PdfReader

        reader = PdfReader(str(file_path))
        pages: list[tuple[int, str]] = []
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((page_num, text))
        return pages

    def load_file(self, path: str | Path) -> list[DocumentChunk]:
        """Load and chunk a single file into DocumentChunk objects."""
        file_path = Path(path)
        if not file_path.exists() or not file_path.is_file():
            raise FileNotFoundError(f"Document not found: {file_path}")

        ext = file_path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported document type: {ext}")

        chunks: list[DocumentChunk] = []
        if ext == ".pdf":
            for page_num, page_text in self._read_pdf_pages(file_path):
                for idx, seg in enumerate(
                    chunk_text(page_text, self.chunk_size, self.chunk_overlap)
                ):
                    chunks.append(
                        DocumentChunk(
                            text=seg,
                            metadata={
                                "source": str(file_path),
                                "filename": file_path.name,
                                "page": page_num,
                                "chunk_index": idx,
                                "file_type": "pdf",
                            },
                        )
                    )
            return chunks

        raw_text = file_path.read_text(encoding="utf-8", errors="ignore")
        if ext == ".json":
            try:
                parsed = json.loads(raw_text)
                raw_text = json.dumps(parsed, indent=2, ensure_ascii=False)
            except json.JSONDecodeError:
                pass

        for idx, seg in enumerate(
            chunk_text(raw_text, self.chunk_size, self.chunk_overlap)
        ):
            chunks.append(
                DocumentChunk(
                    text=seg,
                    metadata={
                        "source": str(file_path),
                        "filename": file_path.name,
                        "chunk_index": idx,
                        "file_type": ext.lstrip("."),
                    },
                )
            )
        return chunks

    def load(self, path: str | Path) -> list[str]:
        """Convenience method returning plain chunk strings from a file or directory."""
        return [c.text for c in self.load_chunks(path)]

    def load_chunks(self, path: str | Path) -> list[DocumentChunk]:
        """Load chunks from either a single file or recursively from a directory."""
        target = Path(path)
        if target.is_file():
            return self.load_file(target)
        if not target.is_dir():
            return []

        all_chunks: list[DocumentChunk] = []
        for item in sorted(target.rglob("*")):
            if item.is_file() and item.suffix.lower() in SUPPORTED_EXTENSIONS:
                all_chunks.extend(self.load_file(item))
        return all_chunks
