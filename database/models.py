"""Database schema dataclasses for contacts, messages, facts, and approvals."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ContactRecord:
    """Represents a WhatsApp contact and personalization settings."""

    contact_id: str
    display_name: str
    phone_number: str = ""
    relationship: str = "contact"
    tone: str = "friendly"
    auto_reply_enabled: bool = False
    blocked: bool = False
    notes: str = ""
    created_at: str = ""
    updated_at: str = ""


@dataclass
class MessageRecord:
    """Represents a single persisted message in a conversation thread."""

    contact_id: str
    role: str
    content: str
    id: Optional[int] = None
    attachment_path: str = ""
    attachment_type: str = ""
    intent: str = ""
    latency_seconds: float = 0.0
    created_at: str = ""


@dataclass
class ContactFactRecord:
    """Represents a persistent long-term fact associated with a contact."""

    contact_id: str
    fact: str
    category: str = "general"
    id: Optional[int] = None
    created_at: str = ""


@dataclass
class ApprovalItem:
    """Represents a drafted reply awaiting or processed by human approval."""

    contact_id: str
    incoming_text: str
    draft_reply: str
    status: str = "pending"
    id: Optional[int] = None
    incoming_message_id: Optional[int] = None
    edited_reply: str = ""
    attachment_path: str = ""
    intent: str = ""
    plan_json: str = "[]"
    delivery_channel: str = "local"
    created_at: str = ""
    decided_at: str = ""
    sent_at: str = ""

    @property
    def final_reply(self) -> str:
        return self.edited_reply.strip() or self.draft_reply


@dataclass
class StyleProfile:
    """Defines the user's personal WhatsApp writing style."""

    persona_name: str = "Kshitiz"
    tone: str = "warm, concise, natural"
    greeting_style: str = "Hey / Hi"
    signoff_style: str = "none (casual chat)"
    max_sentences: int = 3
    use_emojis: bool = False
    common_phrases: list[str] = field(default_factory=list)
    example_replies: list[str] = field(default_factory=list)
