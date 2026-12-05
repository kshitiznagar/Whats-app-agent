"""End-to-end agent orchestrator connecting Phases 1-6."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

from agent.message_classifier import MessageClassifier
from agent.planner import Planner
from agent.safety_manager import SafetyManager
from agent.tool_executor import ToolExecutor
from config import AppConfig
from dashboard.settings import SettingsManager
from database.db import DatabaseManager
from database.models import ApprovalItem
from memory.long_term_memory import LongTermMemory
from memory.vector_store import VectorStore
from models.embedding_model import EmbeddingModel
from models.llm_engine import LocalLLMEngine
from rag.retriever import Retriever
from whatsapp.chat_manager import ChatManager
from whatsapp.message_listener import IncomingWhatsAppMessage
from whatsapp.message_sender import MessageSender


@dataclass
class OrchestratorResult:
    """Full trace of handling an incoming WhatsApp message."""

    contact_id: str
    intent: str
    plan: list[dict[str, Any]]
    tool_outputs: dict[str, Any]
    draft_reply: str
    requires_approval: bool
    auto_sent: bool
    blocked: bool = False
    approval_item: Optional[ApprovalItem] = None
    latency_seconds: float = 0.0
    notes: list[str] = field(default_factory=list)


class Orchestrator:
    """Coordinates memory, RAG, tools, safety checks, LLM drafting, and WhatsApp approval."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        db: Optional[DatabaseManager] = None,
        llm_engine: Optional[LocalLLMEngine] = None,
    ) -> None:
        self.config = config or AppConfig()
        self.config.ensure_directories()

        self.db = db or DatabaseManager(self.config.db_path)
        self.settings_manager = SettingsManager(self.db)
        privacy = self.settings_manager.get_privacy_settings()
        self.safety_manager = SafetyManager(privacy=privacy)

        self.embedding_model = EmbeddingModel(
            model_name=self.config.rag.embedding_model_name,
            backend=self.config.rag.embedding_backend,
            dim=self.config.rag.embedding_dim,
        )
        self.vector_store = VectorStore(self.config.vector_db_dir)
        self.retriever = Retriever(
            embedding_model=self.embedding_model,
            vector_store=self.vector_store,
            top_k=self.config.rag.top_k,
        )
        self.long_term_memory = LongTermMemory(
            db=self.db,
            style_profile_path=self.config.style_profile_path,
        )
        self.chat_manager = ChatManager(
            db=self.db,
            long_term_memory=self.long_term_memory,
            conversations_dir=self.config.conversations_dir,
            max_turns=self.config.llm.max_history_turns,
        )
        self.classifier = MessageClassifier(safety_manager=self.safety_manager)
        self.planner = Planner()
        self.tool_executor = ToolExecutor(
            retriever=self.retriever,
            safety_manager=self.safety_manager,
            documents_dir=self.config.documents_dir,
            multimodal_config=self.config.multimodal,
        )
        self.llm_engine = llm_engine or LocalLLMEngine(self.config.llm)
        self.sender = MessageSender(
            db=self.db,
            chat_manager=self.chat_manager,
            long_term_memory=self.long_term_memory,
            whatsapp_config=self.config.whatsapp,
        )

    def refresh_privacy_settings(self) -> None:
        self.safety_manager.privacy = self.settings_manager.get_privacy_settings()

    def _build_agent_messages(
        self,
        contact_id: str,
        incoming_text: str,
        history: list[dict[str, str]],
        tool_outputs: dict[str, Any],
    ) -> list[dict[str, str]]:
        contact_context = self.long_term_memory.build_contact_context(contact_id)
        system_sections = [
            self.config.llm.system_prompt,
            contact_context,
        ]

        hits = tool_outputs.get("retrieve_docs")
        if hits:
            system_sections.append(self.retriever.format_context(hits))

        if tool_outputs.get("transcribe_audio"):
            system_sections.append(
                f"Voice note transcription/info: {tool_outputs['transcribe_audio']}"
            )
        if tool_outputs.get("analyze_image"):
            system_sections.append(
                f"Attached image analysis: {tool_outputs['analyze_image']}"
            )
        if tool_outputs.get("prepared_attachment"):
            prep = tool_outputs["prepared_attachment"]
            system_sections.append(
                f"Prepared attachment ready to send: {prep['filename']} ({prep['mime_type']})."
            )
        elif tool_outputs.get("search_files") == []:
            system_sections.append(
                "File search checked data/documents and found no matching file."
            )

        messages: list[dict[str, str]] = [
            {"role": "system", "content": "\n\n".join(s for s in system_sections if s)}
        ]
        messages.extend(history)
        if not history or history[-1].get("content") != incoming_text:
            messages.append({"role": "user", "content": incoming_text})
        return messages

    def handle_incoming(self, event: IncomingWhatsAppMessage) -> OrchestratorResult:
        """Process an incoming WhatsApp message end-to-end."""
        start = time.perf_counter()
        self.refresh_privacy_settings()
        contact = self.long_term_memory.get_or_create_contact(
            event.contact_id,
            display_name=event.sender_name,
        )

        if self.safety_manager.is_contact_blocked(contact):
            return OrchestratorResult(
                contact_id=event.contact_id,
                intent="blocked",
                plan=[],
                tool_outputs={},
                draft_reply="",
                requires_approval=True,
                auto_sent=False,
                blocked=True,
                notes=["Contact is blocked in privacy settings."],
            )

        classification = self.classifier.classify_detailed(
            event.text,
            attachment_type=event.attachment_type,
        )
        safe_log_text = self.safety_manager.redact_text(event.text)

        memory = self.chat_manager.get_memory(event.contact_id)
        incoming_record = None
        if self.safety_manager.privacy.store_conversations:
            incoming_record = memory.add_message(
                "user",
                safe_log_text,
                attachment_path=event.attachment_path,
                attachment_type=event.attachment_type,
                intent=classification.intent,
            )
            self.long_term_memory.extract_and_store_facts(
                event.contact_id, safe_log_text
            )

        plan_steps = self.planner.plan_steps(
            classification.intent,
            {
                "text": event.text,
                "attachment_path": event.attachment_path,
                "attachment_type": event.attachment_type,
                "wants_audio_reply": classification.wants_audio_reply,
            },
        )
        tool_outputs = self.tool_executor.run_plan(plan_steps)

        if classification.is_sensitive:
            draft_reply = (
                "I received a message containing sensitive details. "
                "Please review and reply manually."
            )
        else:
            prompt_messages = self._build_agent_messages(
                contact_id=event.contact_id,
                incoming_text=event.text,
                history=memory.get_messages(),
                tool_outputs=tool_outputs,
            )
            gen_result = self.llm_engine.generate_reply(prompt_messages)
            draft_reply = gen_result.text

        attachment_to_send = str(tool_outputs.get("attachment_to_send", ""))
        if tool_outputs.get("wants_audio_reply") and draft_reply:
            try:
                audio_path = self.tool_executor.execute(
                    "synthesize_audio",
                    text=draft_reply,
                    output_path=str(
                        self.config.audio_out_dir
                        / f"reply_{int(time.time() * 1000)}.wav"
                    ),
                )
                tool_outputs["synthesized_audio_path"] = audio_path
                if not attachment_to_send:
                    attachment_to_send = audio_path
            except Exception as exc:
                tool_outputs["synthesize_audio_error"] = str(exc)

        latency = time.perf_counter() - start
        needs_approval = self.safety_manager.requires_approval(
            action="send_attachment" if attachment_to_send else "send_reply",
            recipient=event.contact_id,
            contact=contact,
            text=event.text + "\n" + draft_reply,
            intent=classification.intent,
        )

        approval_item = self.sender.queue_reply(
            contact_id=event.contact_id,
            incoming_text=safe_log_text,
            draft_reply=draft_reply,
            incoming_message_id=incoming_record.id if incoming_record else None,
            attachment_path=attachment_to_send,
            intent=classification.intent,
            plan=[s.to_dict() for s in plan_steps],
        )

        auto_sent = False
        if not needs_approval and approval_item.id is not None:
            approval_item = self.sender.approve_and_send(
                approval_item.id,
                store_conversation=self.safety_manager.privacy.store_conversations,
            )
            auto_sent = True

        return OrchestratorResult(
            contact_id=event.contact_id,
            intent=classification.intent,
            plan=[s.to_dict() for s in plan_steps],
            tool_outputs=tool_outputs,
            draft_reply=draft_reply,
            requires_approval=needs_approval,
            auto_sent=auto_sent,
            approval_item=approval_item,
            latency_seconds=latency,
            notes=classification.reasons,
        )

    def handle_message(self, sender: str, text: str) -> str:
        """Simplified convenience wrapper returning the drafted reply text."""
        result = self.handle_incoming(
            IncomingWhatsAppMessage(
                contact_id=sender,
                sender_name=sender,
                text=text,
            )
        )
        return result.draft_reply
