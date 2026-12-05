"""WhatsApp chat state and contact thread manager (Phase 3)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from config import CONVERSATIONS_DIR
from database.db import DatabaseManager
from database.models import ContactRecord
from memory.conversation_memory import ConversationMemory
from memory.long_term_memory import LongTermMemory


class ChatManager:
    """Manages per-contact conversation threads, memory, and personalization."""

    def __init__(
        self,
        db: DatabaseManager,
        long_term_memory: Optional[LongTermMemory] = None,
        conversations_dir: Path = CONVERSATIONS_DIR,
        max_turns: int = 10,
    ) -> None:
        self.db = db
        self.long_term_memory = long_term_memory or LongTermMemory(db)
        self.conversations_dir = conversations_dir
        self.max_turns = max_turns
        self._memories: dict[str, ConversationMemory] = {}

    def get_memory(self, contact_id: str) -> ConversationMemory:
        """Return or initialize persisted ConversationMemory for contact_id."""
        if contact_id not in self._memories:
            self.db.ensure_contact(contact_id)
            self._memories[contact_id] = ConversationMemory(
                max_turns=self.max_turns,
                contact_id=contact_id,
                db=self.db,
                conversations_dir=self.conversations_dir,
            )
        return self._memories[contact_id]

    def get_chat_context(self, contact_id: str) -> dict:
        """Gather contact profile, long-term context, and recent turns."""
        contact = self.db.ensure_contact(contact_id)
        memory = self.get_memory(contact_id)
        return {
            "contact": contact,
            "long_term_context": self.long_term_memory.build_contact_context(contact_id),
            "recent_messages": memory.get_messages(),
            "facts": [f.fact for f in self.long_term_memory.get_facts(contact_id)],
        }

    def list_chats(self) -> list[dict]:
        """List all known contacts with latest message preview."""
        contacts = self.db.list_contacts()
        chats: list[dict] = []
        for contact in contacts:
            msgs = self.db.get_messages(contact.contact_id, limit=1)
            last_msg = msgs[-1] if msgs else None
            chats.append(
                {
                    "contact": contact,
                    "last_message": last_msg.content if last_msg else "",
                    "last_role": last_msg.role if last_msg else "",
                    "last_timestamp": last_msg.created_at if last_msg else contact.updated_at,
                }
            )
        return chats

    def update_contact(
        self,
        contact_id: str,
        display_name: Optional[str] = None,
        relationship: Optional[str] = None,
        tone: Optional[str] = None,
        auto_reply_enabled: Optional[bool] = None,
        blocked: Optional[bool] = None,
        notes: Optional[str] = None,
    ) -> ContactRecord:
        existing = self.db.ensure_contact(contact_id, display_name=display_name)
        if display_name is not None:
            existing.display_name = display_name
        if relationship is not None:
            existing.relationship = relationship
        if tone is not None:
            existing.tone = tone
        if auto_reply_enabled is not None:
            existing.auto_reply_enabled = auto_reply_enabled
        if blocked is not None:
            existing.blocked = blocked
        if notes is not None:
            existing.notes = notes
        return self.db.upsert_contact(existing)
