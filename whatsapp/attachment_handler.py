"""WhatsApp media and attachment handler (Phase 3)."""
from __future__ import annotations

import mimetypes
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from config import ATTACHMENTS_DIR

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
AUDIO_EXTS = {".ogg", ".opus", ".mp3", ".wav", ".m4a", ".aac", ".aiff"}
PDF_EXTS = {".pdf"}
DOC_EXTS = {".txt", ".md", ".csv", ".json", ".docx", ".xlsx"}

MAX_ATTACHMENT_BYTES = 25 * 1024 * 1024  # 25 MB safety limit


@dataclass
class AttachmentInfo:
    """Normalized metadata for an incoming or outgoing attachment."""

    local_path: str
    filename: str
    category: str
    mime_type: str
    size_bytes: int


class AttachmentHandler:
    """Validates, stores, and classifies WhatsApp attachments."""

    def __init__(self, attachments_dir: Path | str = ATTACHMENTS_DIR) -> None:
        self.attachments_dir = Path(attachments_dir)
        self.attachments_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def classify_extension(path: Path) -> str:
        ext = path.suffix.lower()
        if ext in IMAGE_EXTS:
            return "image"
        if ext in AUDIO_EXTS:
            return "audio"
        if ext in PDF_EXTS:
            return "pdf"
        if ext in DOC_EXTS:
            return "document"
        return "other"

    def ingest_attachment(
        self,
        source_path: str | Path,
        copy_to_store: bool = True,
    ) -> AttachmentInfo:
        """Validate an existing file and optionally copy it into data/attachments/."""
        src = Path(source_path).expanduser().resolve()
        if not src.exists() or not src.is_file():
            raise FileNotFoundError(f"Attachment not found: {src}")

        size_bytes = src.stat().st_size
        if size_bytes > MAX_ATTACHMENT_BYTES:
            raise ValueError(
                f"Attachment exceeds {MAX_ATTACHMENT_BYTES} byte limit: {size_bytes}"
            )

        dest = src
        if copy_to_store and self.attachments_dir.resolve() not in src.parents:
            dest = self.attachments_dir / src.name
            if dest.exists() and dest.resolve() != src:
                dest = self.attachments_dir / f"{src.stem}_{abs(hash(str(src))) % 10000}{src.suffix}"
            shutil.copy2(src, dest)

        mime_type, _ = mimetypes.guess_type(str(dest))
        return AttachmentInfo(
            local_path=str(dest),
            filename=dest.name,
            category=self.classify_extension(dest),
            mime_type=mime_type or "application/octet-stream",
            size_bytes=size_bytes,
        )

    def handle_attachment(self, attachment_path: str) -> dict:
        """Return dictionary representation of processed attachment metadata."""
        info = self.ingest_attachment(attachment_path)
        return {
            "local_path": info.local_path,
            "filename": info.filename,
            "category": info.category,
            "mime_type": info.mime_type,
            "size_bytes": info.size_bytes,
        }
