"""Message intent classifier (Phase 4 — Tool-calling agent)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from agent.safety_manager import SafetyManager

GREETING_RE = re.compile(
    r"^\s*(hi|hello|hey|good morning|good evening|good afternoon|yo|sup)\b",
    re.IGNORECASE,
)
FILE_REQUEST_RE = re.compile(
    r"\b(send|share|attach|find|locate|export|forward)\b.*\b(file|doc|document|pdf|resume|report|notes|invoice|contract|sheet)\b",
    re.IGNORECASE,
)
DOC_QA_RE = re.compile(
    r"\b(according to|in the document|in the pdf|summarize|what does .* say|policy|notes|schedule|agenda|manual|report)\b|\?",
    re.IGNORECASE,
)
VOICE_REPLY_RE = re.compile(
    r"\b(voice note|audio reply|read aloud|speak|tts)\b",
    re.IGNORECASE,
)


@dataclass
class ClassificationResult:
    """Structured intent classification output."""

    intent: str
    confidence: float
    needs_rag: bool = False
    needs_file_search: bool = False
    needs_multimodal: bool = False
    wants_audio_reply: bool = False
    is_sensitive: bool = False
    reasons: list[str] = field(default_factory=list)


class MessageClassifier:
    """Classifies incoming WhatsApp messages by intent and required capabilities."""

    def __init__(self, safety_manager: Optional[SafetyManager] = None) -> None:
        self.safety_manager = safety_manager or SafetyManager()

    def classify_detailed(
        self,
        text: str,
        attachment_type: str = "",
    ) -> ClassificationResult:
        """Classify message text and attachment metadata."""
        cleaned = text.strip()
        sensitive_hits = self.safety_manager.contains_sensitive_content(cleaned)
        wants_audio = bool(VOICE_REPLY_RE.search(cleaned))

        if sensitive_hits:
            return ClassificationResult(
                intent="sensitive",
                confidence=0.98,
                is_sensitive=True,
                wants_audio_reply=wants_audio,
                reasons=sensitive_hits,
            )

        if attachment_type in {"image", "audio", "pdf", "document"}:
            return ClassificationResult(
                intent="multimodal",
                confidence=0.95,
                needs_multimodal=True,
                needs_rag=attachment_type in {"pdf", "document"},
                wants_audio_reply=wants_audio,
                reasons=[f"attachment:{attachment_type}"],
            )

        if FILE_REQUEST_RE.search(cleaned):
            return ClassificationResult(
                intent="file_request",
                confidence=0.9,
                needs_file_search=True,
                needs_rag=True,
                wants_audio_reply=wants_audio,
                reasons=["matched:file_request"],
            )

        if GREETING_RE.search(cleaned) and len(cleaned.split()) <= 6:
            return ClassificationResult(
                intent="greeting",
                confidence=0.9,
                wants_audio_reply=wants_audio,
                reasons=["matched:greeting"],
            )

        if DOC_QA_RE.search(cleaned):
            return ClassificationResult(
                intent="document_qa",
                confidence=0.8,
                needs_rag=True,
                wants_audio_reply=wants_audio,
                reasons=["matched:question_or_doc_qa"],
            )

        return ClassificationResult(
            intent="general_chat",
            confidence=0.65,
            needs_rag=False,
            wants_audio_reply=wants_audio,
            reasons=["default:general_chat"],
        )

    def classify(self, text: str, attachment_type: str = "") -> str:
        """Return the classified intent label."""
        return self.classify_detailed(text, attachment_type=attachment_type).intent
