"""File preparation and attachment packaging tool (Phase 4)."""
from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Optional

from agent.safety_manager import SafetyManager
from config import ATTACHMENTS_DIR, DOCUMENTS_DIR
from whatsapp.attachment_handler import MAX_ATTACHMENT_BYTES


def prepare_file_for_sending(
    file_path: str,
    safety_manager: Optional[SafetyManager] = None,
    allowed_roots: Optional[list[str | Path]] = None,
) -> dict:
    """Validate and package a local file for WhatsApp attachment delivery."""
    path = Path(file_path).expanduser().resolve()
    roots = allowed_roots or [DOCUMENTS_DIR, ATTACHMENTS_DIR]
    safety = safety_manager or SafetyManager()

    if not safety.is_safe_path(path, allowed_roots=roots):
        raise PermissionError(f"Access denied outside allowed directories: {path}")
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    size_bytes = path.stat().st_size
    if size_bytes > MAX_ATTACHMENT_BYTES:
        raise ValueError(f"File too large for WhatsApp ({size_bytes} bytes).")

    mime_type, _ = mimetypes.guess_type(str(path))
    return {
        "ready": True,
        "path": str(path),
        "filename": path.name,
        "mime_type": mime_type or "application/octet-stream",
        "size_bytes": size_bytes,
    }
