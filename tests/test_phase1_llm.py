"""Unit tests for Phase 1 — Local LLM setup and conversational interface."""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import build_config_from_args, parse_args
from config import DEFAULT_MODEL_NAME, LLMConfig
from dashboard.chat_interface import ChatInterface
from memory.conversation_memory import ConversationMemory
from models.llm_engine import (
    LocalLLMEngine,
    format_chat_prompt,
    resolve_device_and_dtype,
)


def test_conversation_memory_trims_to_max_turns() -> None:
    memory = ConversationMemory(max_turns=2)
    for idx in range(3):
        memory.add_message("user", f"u{idx}")
        memory.add_message("assistant", f"a{idx}")

    assert memory.get_messages() == [
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a2"},
    ]

    memory.clear()
    assert memory.get_messages() == []


def test_cli_args_override_config() -> None:
    args = parse_args(["--model", "custom/model", "--device", "cpu", "--max-tokens", "64"])
    cfg = build_config_from_args(args)
    assert cfg.llm.model_name == "custom/model"
    assert cfg.llm.device == "cpu"
    assert cfg.llm.max_new_tokens == 64

    default_args = parse_args([])
    default_cfg = build_config_from_args(default_args)
    assert default_cfg.llm.model_name == DEFAULT_MODEL_NAME


def test_resolve_device_and_dtype() -> None:
    device, dtype = resolve_device_and_dtype("cpu", "auto")
    assert device == "cpu"
    assert dtype == torch.float32

    device_mps, dtype_mps = resolve_device_and_dtype("mps", "auto")
    assert device_mps == "mps"
    assert dtype_mps == torch.float16


def test_format_chat_prompt_fallback_without_template() -> None:
    class BareTokenizer:
        chat_template = None

    rendered = format_chat_prompt(
        BareTokenizer(),
        [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hi"},
        ],
    )
    assert "SYSTEM: Be concise." in rendered
    assert "USER: Hi" in rendered
    assert rendered.endswith("ASSISTANT:")


def test_local_llm_engine_generate_reply_with_mock_model() -> None:
    cfg = LLMConfig(device="cpu", dtype="float32", temperature=0.0, max_new_tokens=16)
    engine = LocalLLMEngine(cfg)

    fake_tokenizer = MagicMock()
    fake_tokenizer.chat_template = None
    fake_tokenizer.pad_token_id = 0
    fake_tokenizer.eos_token_id = 2
    fake_tokenizer.return_value = {
        "input_ids": torch.tensor([[10, 11, 12]]),
        "attention_mask": torch.tensor([[1, 1, 1]]),
    }
    fake_tokenizer.decode.return_value = "Hello! How can I help?"

    fake_model = MagicMock()
    fake_model.generate.return_value = torch.tensor([[10, 11, 12, 20, 21]])

    engine.tokenizer = fake_tokenizer
    engine.model = fake_model

    result = engine.generate_reply([{"role": "user", "content": "Hello"}])
    assert result.text == "Hello! How can I help?"
    assert result.prompt_tokens == 3
    assert result.completion_tokens == 2
    assert result.device == "cpu"


def test_chat_interface_memory_and_commands() -> None:
    cfg = LLMConfig(device="cpu", dtype="float32")
    engine = LocalLLMEngine(cfg)
    engine.generate_reply = MagicMock(
        return_value=MagicMock(
            text="Hi there!",
            latency_seconds=0.12,
            completion_tokens=3,
        )
    )

    chat = ChatInterface(engine=engine, stream=False)
    reply = chat.ask("Hey")
    assert reply == "Hi there!"
    assert len(chat.memory.get_messages()) == 2

    assert chat.handle_command("/system Always answer in one line.") is True
    assert chat.system_prompt == "Always answer in one line."
    assert chat.handle_command("/clear") is True
    assert chat.memory.get_messages() == []
    assert chat.handle_command("/exit") is False

