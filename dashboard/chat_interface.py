"""Interactive CLI conversational interface (Phase 1 + Agent commands)."""
from __future__ import annotations

import sys
import time
from typing import TYPE_CHECKING, Optional

from memory.conversation_memory import ConversationMemory
from models.llm_engine import LocalLLMEngine

if TYPE_CHECKING:
    from agent.orchestrator import Orchestrator

HELP_TEXT = """Commands:
  /help                    Show available commands
  /clear                   Clear conversation memory
  /history                 Show active conversation turns
  /system <prompt>         Update the system prompt for this session
  /stats                   Show model, device, and last reply metrics
  /simulate <id> | <msg>   Simulate an incoming WhatsApp message via Orchestrator
  /approvals               List pending replies in the approval queue
  /approve <id>            Approve and send a pending reply
  /reject <id>             Reject a pending reply
  /index                   Index files in data/documents/ for RAG
  /exit, /quit             Exit the chat
"""


class ChatInterface:
    """Manages a multi-turn local chat session with ConversationMemory."""

    def __init__(
        self,
        engine: LocalLLMEngine,
        memory: Optional[ConversationMemory] = None,
        system_prompt: Optional[str] = None,
        stream: bool = True,
        orchestrator: Optional["Orchestrator"] = None,
    ) -> None:
        self.engine = engine
        self.memory = memory or ConversationMemory(
            max_turns=engine.config.max_history_turns
        )
        self.system_prompt = (
            engine.config.system_prompt if system_prompt is None else system_prompt
        )
        self.stream = stream
        self.orchestrator = orchestrator
        self.last_latency: Optional[float] = None
        self.last_tokens: Optional[int] = None

    def build_messages(self, user_text: str) -> list[dict[str, str]]:
        """Build full prompt messages including system prompt, history, and user turn."""
        messages: list[dict[str, str]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.extend(self.memory.get_messages())
        messages.append({"role": "user", "content": user_text})
        return messages

    def _ensure_orchestrator(self) -> "Orchestrator":
        if self.orchestrator is None:
            from agent.orchestrator import Orchestrator

            self.orchestrator = Orchestrator(llm_engine=self.engine)
        return self.orchestrator

    def handle_command(self, command: str) -> Optional[bool]:
        """Handle slash commands. Returns False to exit, True if handled, None otherwise."""
        stripped = command.strip()
        if not stripped.startswith("/"):
            return None

        parts = stripped.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else ""

        if cmd in {"/exit", "/quit"}:
            print("Goodbye!")
            return False
        if cmd == "/help":
            print(HELP_TEXT)
            return True
        if cmd == "/clear":
            self.memory.clear()
            print("Conversation history cleared.")
            return True
        if cmd == "/history":
            history = self.memory.get_messages()
            if not history:
                print("(No conversation history yet.)")
            else:
                for msg in history:
                    print(f"{msg['role'].capitalize()}: {msg['content']}")
            return True
        if cmd == "/system":
            if not arg:
                print(f"Current system prompt: {self.system_prompt}")
            else:
                self.system_prompt = arg
                print("System prompt updated.")
            return True
        if cmd == "/stats":
            print(f"Model: {self.engine.config.model_name}")
            print(f"Device: {self.engine.device} ({self.engine.torch_dtype})")
            if self.last_latency is not None:
                print(f"Last latency: {self.last_latency:.2f}s")
            if self.last_tokens is not None:
                print(f"Last completion tokens: {self.last_tokens}")
            return True
        if cmd == "/index":
            orch = self._ensure_orchestrator()
            count = orch.retriever.indexer.index_path(orch.config.documents_dir)
            print(
                f"Indexed {count} chunk(s) from {orch.config.documents_dir}. "
                f"Total vectors: {orch.vector_store.count}."
            )
            return True
        if cmd == "/simulate":
            if "|" not in arg:
                print("Usage: /simulate <contact_id> | <message>")
                return True
            contact_id, text = [part.strip() for part in arg.split("|", 1)]
            from whatsapp.message_listener import IncomingWhatsAppMessage

            orch = self._ensure_orchestrator()
            res = orch.handle_incoming(
                IncomingWhatsAppMessage(
                    contact_id=contact_id,
                    sender_name=contact_id,
                    text=text,
                )
            )
            print(f"Intent: {res.intent}")
            print(f"Draft: {res.draft_reply}")
            if res.approval_item:
                print(
                    f"Queue #{res.approval_item.id} status={res.approval_item.status}"
                )
            return True
        if cmd == "/approvals":
            orch = self._ensure_orchestrator()
            pending = orch.db.list_approvals(status="pending")
            if not pending:
                print("(No pending replies.)")
            for item in pending:
                print(
                    f"#{item.id} [{item.contact_id}] ({item.intent}) -> {item.draft_reply}"
                )
            return True
        if cmd == "/approve":
            if not arg.isdigit():
                print("Usage: /approve <id>")
                return True
            orch = self._ensure_orchestrator()
            updated = orch.sender.approve_and_send(int(arg))
            print(
                f"Approved & sent #{updated.id}"
                if updated
                else f"Item #{arg} not found."
            )
            return True
        if cmd == "/reject":
            if not arg.isdigit():
                print("Usage: /reject <id>")
                return True
            orch = self._ensure_orchestrator()
            updated = orch.sender.reject_reply(int(arg))
            print(f"Rejected #{updated.id}" if updated else f"Item #{arg} not found.")
            return True

        print(f"Unknown command: {cmd}. Type /help for options.")
        return True

    def ask(self, user_text: str) -> str:
        """Generate one assistant reply and store both turns in memory."""
        messages = self.build_messages(user_text)
        result = self.engine.generate_reply(messages)
        self.last_latency = result.latency_seconds
        self.last_tokens = result.completion_tokens
        self.memory.add_message("user", user_text)
        self.memory.add_message("assistant", result.text)
        return result.text

    def ask_streaming(self, user_text: str) -> str:
        """Stream an assistant reply to stdout and store both turns in memory."""
        messages = self.build_messages(user_text)
        chunks: list[str] = []
        start = time.perf_counter()
        for chunk in self.engine.stream_reply(messages):
            sys.stdout.write(chunk)
            sys.stdout.flush()
            chunks.append(chunk)
        self.last_latency = time.perf_counter() - start
        self.last_tokens = None

        reply = "".join(chunks).strip()
        self.memory.add_message("user", user_text)
        self.memory.add_message("assistant", reply)
        return reply

    def run(self) -> None:
        """Start the interactive terminal chat loop."""
        print(
            f"Loading {self.engine.config.model_name} on {self.engine.device} "
            f"({self.engine.torch_dtype})..."
        )
        self.engine.load()
        print("Model ready! Type your message or /help for commands.\n")

        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break

            if not user_input:
                continue

            command_result = self.handle_command(user_input)
            if command_result is False:
                break
            if command_result is True:
                continue

            sys.stdout.write("Assistant: ")
            sys.stdout.flush()
            if self.stream:
                self.ask_streaming(user_input)
                print("\n")
            else:
                reply = self.ask(user_input)
                print(f"{reply}\n")
