"""Agent planner (Phase 4 — Tool-calling agent)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class PlanStep:
    """Represents one ordered tool step in an execution plan."""

    tool_name: str
    args: dict[str, Any] = field(default_factory=dict)
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Planner:
    """Creates a structured tool-calling plan for a classified message."""

    def plan_steps(self, intent: str, context: dict[str, Any]) -> list[PlanStep]:
        """Build ordered PlanStep objects from intent and message context."""
        text = str(context.get("text", ""))
        attachment_path = str(context.get("attachment_path", ""))
        attachment_type = str(context.get("attachment_type", ""))
        wants_audio_reply = bool(context.get("wants_audio_reply", False))

        steps: list[PlanStep] = []

        if attachment_path and attachment_type == "audio":
            steps.append(
                PlanStep(
                    tool_name="transcribe_audio",
                    args={"audio_path": attachment_path},
                    description="Transcribe incoming voice note",
                )
            )
        elif attachment_path and attachment_type == "image":
            steps.append(
                PlanStep(
                    tool_name="analyze_image",
                    args={"image_path": attachment_path, "prompt": text},
                    description="Inspect and describe incoming image",
                )
            )
        elif attachment_path and attachment_type in {"pdf", "document"}:
            steps.append(
                PlanStep(
                    tool_name="index_document",
                    args={"file_path": attachment_path},
                    description="Index incoming PDF/document into RAG store",
                )
            )
            steps.append(
                PlanStep(
                    tool_name="retrieve_docs",
                    args={"query": text or "summary main points"},
                    description="Retrieve key excerpts from documents",
                )
            )

        if intent == "file_request":
            steps.append(
                PlanStep(
                    tool_name="search_files",
                    args={"query": text},
                    description="Search local documents matching requested file",
                )
            )
            steps.append(
                PlanStep(
                    tool_name="retrieve_docs",
                    args={"query": text},
                    description="Retrieve matching document excerpts",
                )
            )
        elif intent == "document_qa" and not any(
            s.tool_name == "retrieve_docs" for s in steps
        ):
            steps.append(
                PlanStep(
                    tool_name="retrieve_docs",
                    args={"query": text},
                    description="Retrieve relevant knowledge base excerpts",
                )
            )

        if wants_audio_reply:
            steps.append(
                PlanStep(
                    tool_name="prepare_audio_reply",
                    args={},
                    description="Synthesize spoken voice reply after drafting text",
                )
            )

        return steps

    def plan(self, intent: str, context: dict[str, Any]) -> list[dict[str, Any]]:
        """Return serialized plan step dictionaries."""
        return [step.to_dict() for step in self.plan_steps(intent, context)]
