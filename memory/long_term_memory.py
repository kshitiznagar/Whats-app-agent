"""Long-term contact memory and personal writing-style manager (Phase 2)."""
from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from config import STYLE_PROFILE_PATH
from database.db import DatabaseManager
from database.models import ContactFactRecord, ContactRecord, StyleProfile


class LongTermMemory:
    """Manages contact profiles, persistent facts, and personal WhatsApp writing style."""

    def __init__(
        self,
        db: DatabaseManager,
        style_profile_path: Path | str = STYLE_PROFILE_PATH,
    ) -> None:
        self.db = db
        self.style_profile_path = Path(style_profile_path)
        self.style_profile = self._load_style_profile()

    def _load_style_profile(self) -> StyleProfile:
        if self.style_profile_path.exists():
            data = json.loads(self.style_profile_path.read_text(encoding="utf-8"))
            return StyleProfile(**data)
        profile = StyleProfile()
        self.save_style_profile(profile)
        return profile

    def save_style_profile(self, profile: Optional[StyleProfile] = None) -> StyleProfile:
        if profile is not None:
            self.style_profile = profile
        self.style_profile_path.parent.mkdir(parents=True, exist_ok=True)
        self.style_profile_path.write_text(
            json.dumps(asdict(self.style_profile), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return self.style_profile

    def add_style_example(self, example_reply: str) -> StyleProfile:
        """Record a user-approved reply to personalize future drafts."""
        cleaned = example_reply.strip()
        if cleaned and cleaned not in self.style_profile.example_replies:
            self.style_profile.example_replies.append(cleaned)
            self.style_profile.example_replies = self.style_profile.example_replies[-10:]
            self.save_style_profile()
        return self.style_profile

    def save_fact(
        self, contact_id: str, fact: str, category: str = "general"
    ) -> ContactFactRecord:
        """Store a persistent fact for a contact."""
        self.db.ensure_contact(contact_id)
        return self.db.add_fact(
            ContactFactRecord(contact_id=contact_id, fact=fact.strip(), category=category)
        )

    def get_facts(self, contact_id: str) -> list[ContactFactRecord]:
        return self.db.get_facts(contact_id)

    def extract_and_store_facts(self, contact_id: str, text: str) -> list[str]:
        """Extract simple autobiographical/preference facts from incoming text."""
        patterns = [
            (r"\bmy name is ([A-Z][a-zA-Z\- ]{1,30})", "identity"),
            (r"\bi work at ([A-Za-z0-9&.,\- ]{2,40})", "work"),
            (r"\bi live in ([A-Za-z.,\- ]{2,40})", "location"),
            (r"\bi prefer ([A-Za-z0-9 ,\-]{2,50})", "preference"),
        ]
        saved: list[str] = []
        for pattern, category in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                fact_text = match.group(0).strip()
                self.save_fact(contact_id, fact_text, category=category)
                saved.append(fact_text)
        return saved

    def get_or_create_contact(
        self, contact_id: str, display_name: Optional[str] = None
    ) -> ContactRecord:
        return self.db.ensure_contact(contact_id, display_name=display_name)

    def format_style_instructions(self, contact: Optional[ContactRecord] = None) -> str:
        """Render personal writing style + contact tone instructions for the LLM."""
        style = self.style_profile
        emoji_rule = (
            "Use emojis sparingly when natural."
            if style.use_emojis
            else "Avoid emojis unless the contact uses them first."
        )
        lines = [
            f"Write as {style.persona_name} on WhatsApp.",
            f"Overall tone: {style.tone}.",
            f"Greeting style: {style.greeting_style}; sign-off: {style.signoff_style}.",
            f"Keep replies concise (target <= {style.max_sentences} sentences). {emoji_rule}",
        ]
        if contact is not None:
            lines.append(
                f"Contact context — Name: {contact.display_name}, "
                f"Relationship: {contact.relationship}, Preferred tone: {contact.tone}."
            )
            if contact.notes:
                lines.append(f"Contact notes: {contact.notes}")
        if style.common_phrases:
            lines.append(f"Natural phrases you use: {', '.join(style.common_phrases[:5])}.")
        if style.example_replies:
            examples = " | ".join(style.example_replies[-3:])
            lines.append(f"Style examples from past approved replies: {examples}")
        return "\n".join(lines)

    def build_contact_context(self, contact_id: str) -> str:
        """Build a textual summary of contact profile, facts, and writing style."""
        contact = self.db.get_contact(contact_id)
        facts = self.get_facts(contact_id)
        parts = [self.format_style_instructions(contact)]
        if facts:
            fact_lines = "\n".join(f"- [{f.category}] {f.fact}" for f in facts[:10])
            parts.append(f"Known facts about this contact:\n{fact_lines}")
        return "\n\n".join(parts)
