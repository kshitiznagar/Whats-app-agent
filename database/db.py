"""SQLite persistence layer for WHATSAPP-AI-AGENT."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

from config import DB_PATH
from database.models import (
    ApprovalItem,
    ContactFactRecord,
    ContactRecord,
    MessageRecord,
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class DatabaseManager:
    """Thread-safe SQLite manager for contacts, messages, facts, approvals, and settings."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def initialize(self) -> None:
        """Create tables if they do not yet exist."""
        with self.connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS contacts (
                    contact_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    phone_number TEXT NOT NULL DEFAULT '',
                    relationship TEXT NOT NULL DEFAULT 'contact',
                    tone TEXT NOT NULL DEFAULT 'friendly',
                    auto_reply_enabled INTEGER NOT NULL DEFAULT 0,
                    blocked INTEGER NOT NULL DEFAULT 0,
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    contact_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    attachment_path TEXT NOT NULL DEFAULT '',
                    attachment_type TEXT NOT NULL DEFAULT '',
                    intent TEXT NOT NULL DEFAULT '',
                    latency_seconds REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_messages_contact_id
                    ON messages(contact_id, id);

                CREATE TABLE IF NOT EXISTS contact_facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    contact_id TEXT NOT NULL,
                    fact TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'general',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_facts_contact_id
                    ON contact_facts(contact_id);

                CREATE TABLE IF NOT EXISTS approval_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    contact_id TEXT NOT NULL,
                    incoming_message_id INTEGER,
                    incoming_text TEXT NOT NULL,
                    draft_reply TEXT NOT NULL,
                    edited_reply TEXT NOT NULL DEFAULT '',
                    attachment_path TEXT NOT NULL DEFAULT '',
                    intent TEXT NOT NULL DEFAULT '',
                    plan_json TEXT NOT NULL DEFAULT '[]',
                    status TEXT NOT NULL DEFAULT 'pending',
                    delivery_channel TEXT NOT NULL DEFAULT 'local',
                    created_at TEXT NOT NULL,
                    decided_at TEXT NOT NULL DEFAULT '',
                    sent_at TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_approval_status
                    ON approval_queue(status, id);

                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    # ------------------------------------------------------------------
    # Contacts
    # ------------------------------------------------------------------
    def upsert_contact(self, contact: ContactRecord) -> ContactRecord:
        now = utc_now_iso()
        with self.connection() as conn:
            existing = conn.execute(
                "SELECT created_at FROM contacts WHERE contact_id = ?",
                (contact.contact_id,),
            ).fetchone()
            created_at = existing["created_at"] if existing else (contact.created_at or now)
            conn.execute(
                """
                INSERT INTO contacts (
                    contact_id, display_name, phone_number, relationship, tone,
                    auto_reply_enabled, blocked, notes, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(contact_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    phone_number = excluded.phone_number,
                    relationship = excluded.relationship,
                    tone = excluded.tone,
                    auto_reply_enabled = excluded.auto_reply_enabled,
                    blocked = excluded.blocked,
                    notes = excluded.notes,
                    updated_at = excluded.updated_at
                """,
                (
                    contact.contact_id,
                    contact.display_name,
                    contact.phone_number,
                    contact.relationship,
                    contact.tone,
                    int(contact.auto_reply_enabled),
                    int(contact.blocked),
                    contact.notes,
                    created_at,
                    now,
                ),
            )
        contact.created_at = created_at
        contact.updated_at = now
        return contact

    def get_contact(self, contact_id: str) -> Optional[ContactRecord]:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM contacts WHERE contact_id = ?",
                (contact_id,),
            ).fetchone()
        return self._row_to_contact(row) if row else None

    def ensure_contact(self, contact_id: str, display_name: Optional[str] = None) -> ContactRecord:
        existing = self.get_contact(contact_id)
        if existing:
            return existing
        return self.upsert_contact(
            ContactRecord(
                contact_id=contact_id,
                display_name=display_name or contact_id,
                phone_number=contact_id if contact_id.lstrip("+").isdigit() else "",
            )
        )

    def list_contacts(self) -> list[ContactRecord]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM contacts ORDER BY updated_at DESC, display_name ASC"
            ).fetchall()
        return [self._row_to_contact(r) for r in rows]

    def delete_contact(self, contact_id: str) -> bool:
        with self.connection() as conn:
            cur = conn.execute(
                "DELETE FROM contacts WHERE contact_id = ?", (contact_id,)
            )
        return cur.rowcount > 0

    @staticmethod
    def _row_to_contact(row: sqlite3.Row) -> ContactRecord:
        return ContactRecord(
            contact_id=row["contact_id"],
            display_name=row["display_name"],
            phone_number=row["phone_number"],
            relationship=row["relationship"],
            tone=row["tone"],
            auto_reply_enabled=bool(row["auto_reply_enabled"]),
            blocked=bool(row["blocked"]),
            notes=row["notes"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    # ------------------------------------------------------------------
    # Messages
    # ------------------------------------------------------------------
    def add_message(self, msg: MessageRecord) -> MessageRecord:
        now = msg.created_at or utc_now_iso()
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO messages (
                    contact_id, role, content, attachment_path,
                    attachment_type, intent, latency_seconds, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg.contact_id,
                    msg.role,
                    msg.content,
                    msg.attachment_path,
                    msg.attachment_type,
                    msg.intent,
                    msg.latency_seconds,
                    now,
                ),
            )
            msg.id = int(cur.lastrowid)
            msg.created_at = now
        return msg

    def get_messages(
        self, contact_id: str, limit: int = 50
    ) -> list[MessageRecord]:
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM (
                    SELECT * FROM messages WHERE contact_id = ?
                    ORDER BY id DESC LIMIT ?
                ) sub ORDER BY id ASC
                """,
                (contact_id, limit),
            ).fetchall()
        return [self._row_to_message(r) for r in rows]

    def list_recent_messages(self, limit: int = 50) -> list[MessageRecord]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM messages ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._row_to_message(r) for r in rows]

    def clear_messages(self, contact_id: Optional[str] = None) -> int:
        with self.connection() as conn:
            if contact_id is None:
                cur = conn.execute("DELETE FROM messages")
            else:
                cur = conn.execute(
                    "DELETE FROM messages WHERE contact_id = ?", (contact_id,)
                )
        return cur.rowcount

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> MessageRecord:
        return MessageRecord(
            id=row["id"],
            contact_id=row["contact_id"],
            role=row["role"],
            content=row["content"],
            attachment_path=row["attachment_path"],
            attachment_type=row["attachment_type"],
            intent=row["intent"],
            latency_seconds=float(row["latency_seconds"]),
            created_at=row["created_at"],
        )

    # ------------------------------------------------------------------
    # Contact Facts
    # ------------------------------------------------------------------
    def add_fact(self, fact: ContactFactRecord) -> ContactFactRecord:
        now = fact.created_at or utc_now_iso()
        with self.connection() as conn:
            existing = conn.execute(
                "SELECT id FROM contact_facts WHERE contact_id = ? AND lower(fact) = lower(?)",
                (fact.contact_id, fact.fact),
            ).fetchone()
            if existing:
                fact.id = int(existing["id"])
                fact.created_at = now
                return fact
            cur = conn.execute(
                """
                INSERT INTO contact_facts (contact_id, fact, category, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (fact.contact_id, fact.fact, fact.category, now),
            )
            fact.id = int(cur.lastrowid)
            fact.created_at = now
        return fact

    def get_facts(self, contact_id: str) -> list[ContactFactRecord]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM contact_facts WHERE contact_id = ? ORDER BY id DESC",
                (contact_id,),
            ).fetchall()
        return [
            ContactFactRecord(
                id=r["id"],
                contact_id=r["contact_id"],
                fact=r["fact"],
                category=r["category"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Approval Queue
    # ------------------------------------------------------------------
    def create_approval_item(self, item: ApprovalItem) -> ApprovalItem:
        now = item.created_at or utc_now_iso()
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO approval_queue (
                    contact_id, incoming_message_id, incoming_text, draft_reply,
                    edited_reply, attachment_path, intent, plan_json,
                    status, delivery_channel, created_at, decided_at, sent_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item.contact_id,
                    item.incoming_message_id,
                    item.incoming_text,
                    item.draft_reply,
                    item.edited_reply,
                    item.attachment_path,
                    item.intent,
                    item.plan_json,
                    item.status,
                    item.delivery_channel,
                    now,
                    item.decided_at,
                    item.sent_at,
                ),
            )
            item.id = int(cur.lastrowid)
            item.created_at = now
        return item

    def get_approval_item(self, item_id: int) -> Optional[ApprovalItem]:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM approval_queue WHERE id = ?", (item_id,)
            ).fetchone()
        return self._row_to_approval(row) if row else None

    def list_approvals(
        self, status: Optional[str] = None, limit: int = 50
    ) -> list[ApprovalItem]:
        with self.connection() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM approval_queue WHERE status = ? ORDER BY id DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM approval_queue ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [self._row_to_approval(r) for r in rows]

    def update_approval_status(
        self,
        item_id: int,
        status: str,
        edited_reply: Optional[str] = None,
        delivery_channel: Optional[str] = None,
        mark_sent: bool = False,
    ) -> Optional[ApprovalItem]:
        now = utc_now_iso()
        existing = self.get_approval_item(item_id)
        if not existing:
            return None

        new_edited = existing.edited_reply if edited_reply is None else edited_reply
        new_channel = (
            existing.delivery_channel
            if delivery_channel is None
            else delivery_channel
        )
        sent_at = now if mark_sent else existing.sent_at
        with self.connection() as conn:
            conn.execute(
                """
                UPDATE approval_queue
                SET status = ?, edited_reply = ?, delivery_channel = ?,
                    decided_at = ?, sent_at = ?
                WHERE id = ?
                """,
                (status, new_edited, new_channel, now, sent_at, item_id),
            )
        return self.get_approval_item(item_id)

    @staticmethod
    def _row_to_approval(row: sqlite3.Row) -> ApprovalItem:
        return ApprovalItem(
            id=row["id"],
            contact_id=row["contact_id"],
            incoming_message_id=row["incoming_message_id"],
            incoming_text=row["incoming_text"],
            draft_reply=row["draft_reply"],
            edited_reply=row["edited_reply"],
            attachment_path=row["attachment_path"],
            intent=row["intent"],
            plan_json=row["plan_json"],
            status=row["status"],
            delivery_channel=row["delivery_channel"],
            created_at=row["created_at"],
            decided_at=row["decided_at"],
            sent_at=row["sent_at"],
        )

    # ------------------------------------------------------------------
    # Settings & Analytics
    # ------------------------------------------------------------------
    def set_setting(self, key: str, value: object) -> None:
        encoded = json.dumps(value)
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO settings (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, encoded),
            )

    def get_setting(self, key: str, default: object = None) -> object:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT value FROM settings WHERE key = ?", (key,)
            ).fetchone()
        if not row:
            return default
        return json.loads(row["value"])

    def get_analytics_snapshot(self) -> dict:
        with self.connection() as conn:
            total_contacts = conn.execute(
                "SELECT COUNT(*) AS c FROM contacts"
            ).fetchone()["c"]
            total_messages = conn.execute(
                "SELECT COUNT(*) AS c FROM messages"
            ).fetchone()["c"]
            avg_latency_row = conn.execute(
                "SELECT AVG(latency_seconds) AS avg_lat FROM messages WHERE role = 'assistant' AND latency_seconds > 0"
            ).fetchone()
            intent_rows = conn.execute(
                "SELECT intent, COUNT(*) AS c FROM messages WHERE intent != '' GROUP BY intent ORDER BY c DESC"
            ).fetchall()
            approval_rows = conn.execute(
                "SELECT status, COUNT(*) AS c FROM approval_queue GROUP BY status"
            ).fetchall()

        return {
            "total_contacts": int(total_contacts),
            "total_messages": int(total_messages),
            "avg_latency_seconds": round(
                float(avg_latency_row["avg_lat"] or 0.0), 3
            ),
            "intents": {r["intent"]: int(r["c"]) for r in intent_rows},
            "approvals": {r["status"]: int(r["c"]) for r in approval_rows},
        }


def get_connection(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    """Return a standalone SQLite connection with schema initialized."""
    manager = DatabaseManager(db_path=db_path)
    conn = sqlite3.connect(str(manager.db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn
