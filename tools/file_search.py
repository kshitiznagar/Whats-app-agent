"""Local file search tool with path-safety enforcement (Phase 4)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from agent.safety_manager import SafetyManager
from config import DOCUMENTS_DIR

SEARCHABLE_TEXT_EXTS = {".txt", ".md", ".markdown", ".csv", ".json"}


def search_files(
    query: str,
    root_dir: str | Path = DOCUMENTS_DIR,
    safety_manager: Optional[SafetyManager] = None,
    max_results: int = 10,
) -> list[dict]:
    """Search filenames and text contents under root_dir matching query terms."""
    root = Path(root_dir).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        return []

    safety = safety_manager or SafetyManager()
    if not safety.is_safe_path(root, allowed_roots=[root]):
        raise PermissionError(f"Unsafe search directory: {root}")

    terms = [t.lower() for t in query.split() if len(t) > 1] or [query.lower()]
    matches: list[dict] = []

    for file_path in sorted(root.rglob("*")):
        if not file_path.is_file() or file_path.name.startswith("."):
            continue
        if not safety.is_safe_path(file_path, allowed_roots=[root]):
            continue

        filename_lower = file_path.name.lower()
        name_hits = sum(1 for t in terms if t in filename_lower)
        snippet = ""
        content_hits = 0

        if file_path.suffix.lower() in SEARCHABLE_TEXT_EXTS:
            text = file_path.read_text(encoding="utf-8", errors="ignore")
            lowered = text.lower()
            for term in terms:
                if term in lowered:
                    content_hits += 1
                    if not snippet:
                        idx = lowered.find(term)
                        start = max(0, idx - 60)
                        end = min(len(text), idx + 140)
                        snippet = " ".join(text[start:end].split())
        elif file_path.suffix.lower() == ".pdf":
            try:
                from pypdf import PdfReader

                reader = PdfReader(str(file_path))
                for page in reader.pages[:5]:
                    page_text = page.extract_text() or ""
                    lowered = page_text.lower()
                    for term in terms:
                        if term in lowered:
                            content_hits += 1
                            if not snippet:
                                idx = lowered.find(term)
                                snippet = " ".join(
                                    page_text[max(0, idx - 60) : idx + 140].split()
                                )
            except Exception:
                pass

        score = name_hits * 3 + content_hits
        if score > 0:
            matches.append(
                {
                    "path": str(file_path),
                    "filename": file_path.name,
                    "score": score,
                    "match_type": "filename+content"
                    if (name_hits and content_hits)
                    else ("filename" if name_hits else "content"),
                    "snippet": snippet,
                }
            )

    matches.sort(key=lambda m: m["score"], reverse=True)
    return matches[:max_results]
