"""WhatsApp incoming message listener & webhook payload parser (Phase 3)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

from whatsapp.attachment_handler import AttachmentHandler


@dataclass
class IncomingWhatsAppMessage:
    """Normalized incoming WhatsApp message event."""

    contact_id: str
    sender_name: str
    text: str
    attachment_path: str = ""
    attachment_type: str = ""
    external_message_id: str = ""
    source: str = "local"


class MessageListener:
    """Normalizes WhatsApp Cloud API webhooks and local simulated incoming messages."""

    def __init__(
        self,
        on_message: Optional[Callable[[IncomingWhatsAppMessage], Any]] = None,
        attachment_handler: Optional[AttachmentHandler] = None,
    ) -> None:
        self.on_message = on_message
        self.attachment_handler = attachment_handler or AttachmentHandler()
        self.running = False

    def parse_cloud_webhook(self, payload: dict[str, Any]) -> list[IncomingWhatsAppMessage]:
        """Extract normalized messages from a Meta WhatsApp Cloud API webhook payload."""
        events: list[IncomingWhatsAppMessage] = []
        for entry in payload.get("entry", []):
            for change in entry.get("changes", []):
                value = change.get("value", {})
                contacts = {
                    c.get("wa_id", ""): c.get("profile", {}).get("name", "")
                    for c in value.get("contacts", [])
                }
                for msg in value.get("messages", []):
                    sender = str(msg.get("from", "unknown"))
                    msg_type = str(msg.get("type", "text"))
                    text = ""
                    attachment_type = ""
                    if msg_type == "text":
                        text = msg.get("text", {}).get("body", "")
                    elif msg_type in {"image", "audio", "document", "video"}:
                        attachment_type = msg_type
                        media_obj = msg.get(msg_type, {})
                        caption = media_obj.get("caption", "")
                        media_id = media_obj.get("id", "")
                        text = caption or f"[Incoming {msg_type} media_id={media_id}]"
                    else:
                        text = f"[Unsupported WhatsApp message type: {msg_type}]"

                    events.append(
                        IncomingWhatsAppMessage(
                            contact_id=sender,
                            sender_name=contacts.get(sender) or sender,
                            text=text,
                            attachment_type=attachment_type,
                            external_message_id=str(msg.get("id", "")),
                            source="whatsapp_cloud",
                        )
                    )
        return events

    def receive_local_message(
        self,
        contact_id: str,
        text: str,
        sender_name: Optional[str] = None,
        attachment_path: str = "",
    ) -> Any:
        """Ingest a simulated or CLI incoming message and dispatch to on_message."""
        attachment_type = ""
        stored_path = ""
        if attachment_path:
            info = self.attachment_handler.ingest_attachment(attachment_path)
            stored_path = info.local_path
            attachment_type = info.category

        event = IncomingWhatsAppMessage(
            contact_id=contact_id,
            sender_name=sender_name or contact_id,
            text=text,
            attachment_path=stored_path,
            attachment_type=attachment_type,
            source="local",
        )
        if self.on_message is None:
            return event
        return self.on_message(event)

    def process_webhook_payload(self, payload: dict[str, Any]) -> list[Any]:
        """Parse a Cloud API payload and dispatch every extracted message."""
        results = []
        for event in self.parse_cloud_webhook(payload):
            if self.on_message is not None:
                results.append(self.on_message(event))
            else:
                results.append(event)
        return results

    def start(self) -> None:
        self.running = True

    def stop(self) -> None:
        self.running = False
