"""Central configuration for WHATSAPP-AI-AGENT across all phases."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
CONVERSATIONS_DIR = DATA_DIR / "conversations"
VECTOR_DB_DIR = DATA_DIR / "vector_db"
ATTACHMENTS_DIR = DATA_DIR / "attachments"
AUDIO_OUT_DIR = DATA_DIR / "audio"
DB_PATH = DATA_DIR / "whatsapp_agent.db"
STYLE_PROFILE_PATH = DATA_DIR / "style_profile.json"

DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, concise WhatsApp AI assistant. "
    "Reply naturally, accurately, and clearly."
)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw is not None else default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw is not None else default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class LLMConfig:
    """Configuration for local Hugging Face Transformers inference."""

    model_name: str = field(
        default_factory=lambda: os.getenv("WHATSAPP_AGENT_MODEL", DEFAULT_MODEL_NAME)
    )
    device: str = field(
        default_factory=lambda: os.getenv("WHATSAPP_AGENT_DEVICE", "auto")
    )
    dtype: str = field(
        default_factory=lambda: os.getenv("WHATSAPP_AGENT_DTYPE", "auto")
    )
    max_new_tokens: int = field(
        default_factory=lambda: _env_int("WHATSAPP_AGENT_MAX_NEW_TOKENS", 256)
    )
    temperature: float = field(
        default_factory=lambda: _env_float("WHATSAPP_AGENT_TEMPERATURE", 0.7)
    )
    top_p: float = field(
        default_factory=lambda: _env_float("WHATSAPP_AGENT_TOP_P", 0.9)
    )
    max_history_turns: int = field(
        default_factory=lambda: _env_int("WHATSAPP_AGENT_MAX_HISTORY_TURNS", 10)
    )
    system_prompt: str = field(
        default_factory=lambda: os.getenv(
            "WHATSAPP_AGENT_SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT
        )
    )


@dataclass
class RAGConfig:
    """Configuration for document chunking, embeddings, and vector search."""

    embedding_backend: str = field(
        default_factory=lambda: os.getenv("WHATSAPP_AGENT_EMBED_BACKEND", "local")
    )
    embedding_model_name: str = field(
        default_factory=lambda: os.getenv(
            "WHATSAPP_AGENT_EMBED_MODEL", "BAAI/bge-small-en-v1.5"
        )
    )
    embedding_dim: int = field(
        default_factory=lambda: _env_int("WHATSAPP_AGENT_EMBED_DIM", 384)
    )
    chunk_size: int = field(
        default_factory=lambda: _env_int("WHATSAPP_AGENT_CHUNK_SIZE", 500)
    )
    chunk_overlap: int = field(
        default_factory=lambda: _env_int("WHATSAPP_AGENT_CHUNK_OVERLAP", 80)
    )
    top_k: int = field(default_factory=lambda: _env_int("WHATSAPP_AGENT_RAG_TOP_K", 4))


@dataclass
class WhatsAppConfig:
    """Configuration for WhatsApp Cloud API & local webhook simulator."""

    access_token: str = field(
        default_factory=lambda: os.getenv("WHATSAPP_ACCESS_TOKEN", "")
    )
    phone_number_id: str = field(
        default_factory=lambda: os.getenv("WHATSAPP_PHONE_NUMBER_ID", "")
    )
    verify_token: str = field(
        default_factory=lambda: os.getenv(
            "WHATSAPP_VERIFY_TOKEN", "whatsapp-agent-verify"
        )
    )
    api_version: str = field(
        default_factory=lambda: os.getenv("WHATSAPP_API_VERSION", "v20.0")
    )
    default_require_approval: bool = field(
        default_factory=lambda: _env_bool("WHATSAPP_REQUIRE_APPROVAL", True)
    )

    @property
    def cloud_api_configured(self) -> bool:
        return bool(self.access_token and self.phone_number_id)


@dataclass
class MultimodalConfig:
    """Configuration for audio transcription, TTS, and image understanding."""

    whisper_model: str = field(
        default_factory=lambda: os.getenv("WHATSAPP_AGENT_WHISPER_MODEL", "")
    )
    vision_model: str = field(
        default_factory=lambda: os.getenv("WHATSAPP_AGENT_VISION_MODEL", "")
    )
    tts_voice: str = field(
        default_factory=lambda: os.getenv("WHATSAPP_AGENT_TTS_VOICE", "Samantha")
    )


@dataclass
class DashboardConfig:
    """Configuration for the Phase 6 web dashboard and API server."""

    host: str = field(
        default_factory=lambda: os.getenv("WHATSAPP_DASHBOARD_HOST", "127.0.0.1")
    )
    port: int = field(
        default_factory=lambda: _env_int("WHATSAPP_DASHBOARD_PORT", 8000)
    )


@dataclass
class AppConfig:
    """Top-level application configuration."""

    base_dir: Path = BASE_DIR
    data_dir: Path = DATA_DIR
    documents_dir: Path = DOCUMENTS_DIR
    conversations_dir: Path = CONVERSATIONS_DIR
    vector_db_dir: Path = VECTOR_DB_DIR
    attachments_dir: Path = ATTACHMENTS_DIR
    audio_out_dir: Path = AUDIO_OUT_DIR
    db_path: Path = DB_PATH
    style_profile_path: Path = STYLE_PROFILE_PATH
    llm: LLMConfig = field(default_factory=LLMConfig)
    rag: RAGConfig = field(default_factory=RAGConfig)
    whatsapp: WhatsAppConfig = field(default_factory=WhatsAppConfig)
    multimodal: MultimodalConfig = field(default_factory=MultimodalConfig)
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)

    def ensure_directories(self) -> None:
        """Create required runtime data folders if missing."""
        for folder in (
            self.data_dir,
            self.documents_dir,
            self.conversations_dir,
            self.vector_db_dir,
            self.attachments_dir,
            self.audio_out_dir,
        ):
            folder.mkdir(parents=True, exist_ok=True)
