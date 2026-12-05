"""WhatsApp outgoing message sender with human approval workflow (Phase 3)."""
from __future__ import annotations

import json
from typing import Optional

from config import WhatsAppConfig
from database.db import DatabaseManager
from database.models import ApprovalItem
from memory.long_term_memory import LongTermMemory
from whatsapp.chat_manager import ChatManager


class MessageSender:
    """Queues drafted replies for human approval and delivers approved replies."""

    def __init__(
        self,
        db: DatabaseManager,
        chat_manager: Optional[ChatManager] = None,
        long_term_memory: Optional[LongTermMemory] = None,
        whatsapp_config: Optional[WhatsAppConfig] = None,
    ) -> None:
        self.db = db
        self.chat_manager = chat_manager or ChatManager(db)
        self.long_term_memory = long_term_memory or LongTermMemory(db)
        self.whatsapp_config = whatsapp_config or WhatsAppConfig()

    def queue_reply(
        self,
        contact_id: str,
        incoming_text: str,
        draft_reply: str,
        incoming_message_id: Optional[int] = None,
        attachment_path: str = "",
        intent: str = "",
        plan: Optional[list[dict]] = None,
    ) -> ApprovalItem:
        """Add a drafted reply to the persistent human approval queue."""
        item = ApprovalItem(
            contact_id=contact_id,
            incoming_message_id=incoming_message_id,
            incoming_text=incoming_text,
            draft_reply=draft_reply,
            attachment_path=attachment_path,
            intent=intent,
            plan_json=json.dumps(plan or []),
            status="pending",
            delivery_channel="cloud_api"
            if self.whatsapp_config.cloud_api_configured
            else "local_outbox",
        )
        return self.db.create_approval_item(item)

    def send_message(
        self,
        recipient: str,
        text: str,
        attachment_path: str = "",
    ) -> bool:
        """Deliver a message via WhatsApp Cloud API (if configured) or local outbox."""
        if self.whatsapp_config.cloud_api_configured:
            import httpx

            url = (
                f"https://graph.facebook.com/{self.whatsapp_config.api_version}/"
                f"{self.whatsapp_config.phone_number_id}/messages"
            )
            headers = {
                "Authorization": f"Bearer {self.whatsapp_config.access_token}",
                "Content-Type": "application/json",
            }
            payload = {
                "messaging_product": "whatsapp",
                "to": recipient,
                "type": "text",
                "text": {"body": text},
            }
            response = httpx.post(url, headers=headers, json=payload, timeout=15.0)
            response.raise_for_status()
            return True

        # Local mode: persisted via ConversationMemory / DB outbox
        return True

    def approve_and_send(
        self,
        item_id: int,
        edited_reply: Optional[str] = None,
        store_conversation: bool = True,
    ) -> Optional[ApprovalItem]:
        """Approve (optionally editing) a queued reply, send it, and log it."""
        item = self.db.get_approval_item(item_id)
        if not item:
            return None

        final_text = (edited_reply or "").strip() or item.draft_reply
        channel = (
            "cloud_api" if self.whatsapp_config.cloud_api_configured else "local_outbox"
        )
        sent_ok = self.send_message(
            recipient=item.contact_id,
            text=final_text,
            attachment_path=item.attachment_path,
        )
        if not sent_ok:
            return self.db.update_approval_status(
                item_id, status="failed", edited_reply=edited_reply
            )

        updated = self.db.update_approval_status(
            item_id,
            status="sent",
            edited_reply=final_text if edited_reply is not None else item.edited_reply,
            delivery_channel=channel,
            mark_sent=True,
        )
        if store_conversation:
            memory = self.chat_manager.get_memory(item.contact_id)
            memory.add_message(
                "assistant",
                final_text,
                attachment_path=item.attachment_path,
                intent=item.intent,
            )
            self.long_term_memory.add_style_example(final_text)
        return updated

    def reject_reply(self, item_id: int) -> Optional[ApprovalItem]:
        """Reject a queued reply without sending."""
        return self.db.update_approval_status(item_id, status="rejected")
