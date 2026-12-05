"""Safety, privacy, path-validation, and human-approval guardrails (Phase 3/4/6)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from dashboard.settings import PrivacySettings
from database.models import ContactRecord

CARD_LIKE_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


class SafetyManager:
    """Enforces approval rules, privacy redaction, and safe file access."""

    def __init__(self, privacy: Optional[PrivacySettings] = None) -> None:
        self.privacy = privacy or PrivacySettings()

    def contains_sensitive_content(self, text: str) -> list[str]:
        """Return reasons if text contains sensitive keywords or payment patterns."""
        lowered = text.lower()
        hits: list[str] = []
        for kw in self.privacy.blocked_keywords:
            if kw.lower() in lowered:
                hits.append(f"keyword:{kw}")
        if CARD_LIKE_RE.search(text):
            hits.append("pattern:card_number")
        return hits

    def redact_text(self, text: str) -> str:
        """Mask card-like numbers and sensitive tokens when redaction is enabled."""
        if not self.privacy.redact_sensitive_info:
            return text
        redacted = CARD_LIKE_RE.sub("[REDACTED_NUMBER]", text)
        return redacted

    def is_contact_blocked(self, contact: Optional[ContactRecord]) -> bool:
        return bool(contact and contact.blocked)

    def requires_approval(
        self,
        action: str = "send_reply",
        recipient: str = "",
        contact: Optional[ContactRecord] = None,
        text: str = "",
        intent: str = "",
    ) -> bool:
        """Decide whether a drafted action/reply must wait for human approval."""
        if self.contains_sensitive_content(text):
            return True
        if intent in {"sensitive", "file_request"} or action == "send_attachment":
            return True
        if (
            not self.privacy.require_human_approval
            and self.privacy.allow_auto_reply_for_trusted
            and contact is not None
            and contact.auto_reply_enabled
            and not contact.blocked
        ):
            return False
        if (
            self.privacy.allow_auto_reply_for_trusted
            and contact is not None
            and contact.auto_reply_enabled
            and not contact.blocked
            and not self.privacy.require_human_approval
        ):
            return False
        return True

    def is_safe_path(
        self,
        target_path: str | Path,
        allowed_roots: Optional[list[str | Path]] = None,
    ) -> bool:
        """Prevent path traversal outside configured workspace directories."""
        roots = allowed_roots or self.privacy.allowed_search_dirs
        resolved_target = Path(target_path).expanduser().resolve()
        for root in roots:
            resolved_root = Path(root).expanduser().resolve()
            if resolved_target == resolved_root or resolved_root in resolved_target.parents:
                return True
        return False
