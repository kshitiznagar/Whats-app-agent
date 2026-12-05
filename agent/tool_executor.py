"""Tool executor with registered agent capabilities (Phase 4)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

from agent.planner import PlanStep
from agent.safety_manager import SafetyManager
from config import ATTACHMENTS_DIR, DOCUMENTS_DIR, MultimodalConfig
from rag.retriever import Retriever
from tools.audio_processor import synthesize_audio, transcribe_audio
from tools.file_search import search_files
from tools.file_sender import prepare_file_for_sending
from tools.image_processor import describe_image


class ToolExecutor:
    """Registers and safely executes Phase 4 & Phase 5 agent tools."""

    def __init__(
        self,
        retriever: Optional[Retriever] = None,
        safety_manager: Optional[SafetyManager] = None,
        documents_dir: Path | str = DOCUMENTS_DIR,
        multimodal_config: Optional[MultimodalConfig] = None,
    ) -> None:
        self.retriever = retriever or Retriever()
        self.safety_manager = safety_manager or SafetyManager()
        self.documents_dir = Path(documents_dir)
        self.multimodal_config = multimodal_config or MultimodalConfig()
        self._registry: dict[str, Callable[..., Any]] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        self.register("search_files", self._tool_search_files)
        self.register("prepare_attachment", self._tool_prepare_attachment)
        self.register("retrieve_docs", self._tool_retrieve_docs)
        self.register("index_document", self._tool_index_document)
        self.register("transcribe_audio", self._tool_transcribe_audio)
        self.register("analyze_image", self._tool_analyze_image)
        self.register("synthesize_audio", self._tool_synthesize_audio)

    def register(self, tool_name: str, fn: Callable[..., Any]) -> None:
        self._registry[tool_name] = fn

    def list_tools(self) -> list[str]:
        return sorted(self._registry.keys())

    def _tool_search_files(self, query: str) -> list[dict]:
        return search_files(
            query=query,
            root_dir=self.documents_dir,
            safety_manager=self.safety_manager,
        )

    def _tool_prepare_attachment(self, file_path: str) -> dict:
        return prepare_file_for_sending(
            file_path=file_path,
            safety_manager=self.safety_manager,
            allowed_roots=[self.documents_dir, ATTACHMENTS_DIR],
        )

    def _tool_retrieve_docs(self, query: str, top_k: int = 4) -> list[dict]:
        self.retriever.ensure_indexed(self.documents_dir)
        return self.retriever.retrieve(query=query, top_k=top_k)

    def _tool_index_document(self, file_path: str) -> int:
        return self.retriever.indexer.index_path(file_path)

    def _tool_transcribe_audio(self, audio_path: str) -> str:
        return transcribe_audio(
            audio_path=audio_path,
            model_name=self.multimodal_config.whisper_model,
        )

    def _tool_analyze_image(self, image_path: str, prompt: str = "") -> str:
        from models.vision_model import VisionModel

        model = VisionModel(model_name=self.multimodal_config.vision_model)
        return describe_image(image_path=image_path, prompt=prompt, vision_model=model)

    def _tool_synthesize_audio(self, text: str, output_path: Optional[str] = None) -> str:
        out = synthesize_audio(
            text=text,
            output_path=output_path,
            voice=self.multimodal_config.tts_voice,
        )
        return str(out)

    def execute(self, tool_name: str, **kwargs) -> Any:
        """Execute a registered tool by name."""
        if tool_name not in self._registry:
            raise KeyError(f"Unknown tool: {tool_name}")
        return self._registry[tool_name](**kwargs)

    def run_plan(self, steps: list[PlanStep]) -> dict[str, Any]:
        """Execute planned pre-generation steps and collect outputs."""
        outputs: dict[str, Any] = {}
        prepared_attachment = ""

        for step in steps:
            if step.tool_name == "prepare_audio_reply":
                outputs["wants_audio_reply"] = True
                continue
            try:
                result = self.execute(step.tool_name, **step.args)
                outputs[step.tool_name] = result
                if step.tool_name == "search_files" and isinstance(result, list) and result:
                    top_path = result[0]["path"]
                    prep = self.execute("prepare_attachment", file_path=top_path)
                    outputs["prepared_attachment"] = prep
                    prepared_attachment = prep["path"]
            except Exception as exc:
                outputs[f"{step.tool_name}_error"] = str(exc)

        if prepared_attachment:
            outputs["attachment_to_send"] = prepared_attachment
        return outputs
