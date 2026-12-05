"""Short-term & persisted conversation memory (Phase 1 & 2)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from config import CONVERSATIONS_DIR
from database.models import MessageRecord

if TYPE_CHECKING:
    from database.db import DatabaseManager


@dataclass
class ConversationMemory:
    """Stores recent turns in memory and optionally persists them to SQLite + JSON."""

    max_turns: int = 10
    contact_id: str = "default"
    db: Optional["DatabaseManager"] = None
    conversations_dir: Path = CONVERSATIONS_DIR
    messages: list[dict[str, str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.db is not None and not self.messages:
            self.load_from_db()

    def load_from_db(self) -> None:
        """Load the latest turns for contact_id from SQLite."""
        if self.db is None:
            return
        max_messages = max(1, self.max_turns * 2)
        records = self.db.get_messages(self.contact_id, limit=max_messages)
        self.messages = [
            {"role": rec.role, "content": rec.content} for rec in records
        ]

    def add_message(
        self,
        role: str,
        content: str,
        attachment_path: str = "",
        attachment_type: str = "",
        intent: str = "",
        latency_seconds: float = 0.0,
        persist: bool = True,
    ) -> Optional[MessageRecord]:
        """Append a message, trim window, and optionally persist to SQLite & JSON."""
        self.messages.append({"role": role, "content": content})
        max_messages = self.max_turns * 2
        if max_messages > 0 and len(self.messages) > max_messages:
            self.messages = self.messages[-max_messages:]

        record: Optional[MessageRecord] = None
        if persist and self.db is not None:
            self.db.ensure_contact(self.contact_id)
            record = self.db.add_message(
                MessageRecord(
                    contact_id=self.contact_id,
                    role=role,
                    content=content,
                    attachment_path=attachment_path,
                    attachment_type=attachment_type,
                    intent=intent,
                    latency_seconds=latency_seconds,
                )
            )
            self._export_json()
        return record

    def _export_json(self) -> None:
        if self.db is None:
            return
        safe_id = "".join(
            ch if ch.isalnum() or ch in {"-", "_"} else "_"
            for ch in self.contact_id
        )
        self.conversations_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.conversations_dir / f"{safe_id}.json"
        records = self.db.get_messages(self.contact_id, limit=500)
        payload = [
            {
                "id": r.id,
                "role": r.role,
                "content": r.content,
                "attachment_path": r.attachment_path,
                "attachment_type": r.attachment_type,
                "intent": r.intent,
                "created_at": r.created_at,
            }
            for r in records
        ]
        out_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def get_messages(self) -> list[dict[str, str]]:
        """Return a copy of the stored message history."""
        return list(self.messages)

    def clear(self, clear_db: bool = False) -> None:
        """Reset active memory (and optionally delete persisted SQLite history)."""
        self.messages.clear()
        if clear_db and self.db is not None:
            self.db.clear_messages(self.contact_id)
            self._export_json()
