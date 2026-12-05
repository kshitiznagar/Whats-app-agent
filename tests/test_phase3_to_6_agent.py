"""Tests for Phases 3-6 — WhatsApp workflow, tools, multimodal, dashboard, and privacy."""
from __future__ import annotations

import shutil
import sys
import wave
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agent.orchestrator import Orchestrator
from agent.safety_manager import SafetyManager
from config import AppConfig, LLMConfig
from dashboard.web_app import create_dashboard_app
from models.llm_engine import GenerationResult
from tools.audio_processor import synthesize_audio, transcribe_audio
from tools.file_search import search_files
from tools.file_sender import prepare_file_for_sending
from tools.image_processor import describe_image
from whatsapp.message_listener import IncomingWhatsAppMessage, MessageListener


def _make_config(tmp_path: Path) -> AppConfig:
    cfg = AppConfig(
        base_dir=tmp_path,
        data_dir=tmp_path / "data",
        documents_dir=tmp_path / "data" / "documents",
        conversations_dir=tmp_path / "data" / "conversations",
        vector_db_dir=tmp_path / "data" / "vector_db",
        attachments_dir=tmp_path / "data" / "attachments",
        audio_out_dir=tmp_path / "data" / "audio",
        db_path=tmp_path / "data" / "agent.db",
        style_profile_path=tmp_path / "data" / "style.json",
        llm=LLMConfig(device="cpu", dtype="float32"),
    )
    cfg.ensure_directories()
    return cfg


def _make_mock_llm(reply: str = "Sounds good, I'll check on that right away!") -> MagicMock:
    llm = MagicMock()
    llm.config = LLMConfig(device="cpu", dtype="float32")
    llm.device = "cpu"
    llm.generate_reply.return_value = GenerationResult(
        text=reply,
        model_name="mock-llm",
        device="cpu",
        prompt_tokens=20,
        completion_tokens=10,
        latency_seconds=0.05,
    )
    return llm


def _create_sample_wav(path: Path) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 8000)  # 0.5 seconds of silence


def _create_sample_png(path: Path) -> None:
    img = Image.new("RGB", (64, 48), color=(30, 144, 255))
    img.save(path)


def test_whatsapp_cloud_webhook_parsing() -> None:
    listener = MessageListener()
    payload = {
        "entry": [
            {
                "changes": [
                    {
                        "value": {
                            "contacts": [
                                {"wa_id": "15551234567", "profile": {"name": "Sam"}}
                            ],
                            "messages": [
                                {
                                    "from": "15551234567",
                                    "id": "wamid.123",
                                    "type": "text",
                                    "text": {"body": "Hey, can you send the roadmap?"},
                                }
                            ],
                        }
                    }
                ]
            }
        ]
    }
    events = listener.parse_cloud_webhook(payload)
    assert len(events) == 1
    assert events[0].contact_id == "15551234567"
    assert events[0].sender_name == "Sam"
    assert "roadmap" in events[0].text


def test_file_search_and_safety_path_guard(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    target = docs / "q4_budget_report.txt"
    target.write_text("Q4 marketing budget is 12000 USD.", encoding="utf-8")

    matches = search_files("budget report", root_dir=docs)
    assert len(matches) == 1
    assert matches[0]["filename"] == "q4_budget_report.txt"

    safety = SafetyManager()
    outside = tmp_path / "secret.txt"
    outside.write_text("top secret", encoding="utf-8")

    prep = prepare_file_for_sending(
        str(target), safety_manager=safety, allowed_roots=[docs]
    )
    assert prep["ready"] is True

    try:
        prepare_file_for_sending(
            str(outside), safety_manager=safety, allowed_roots=[docs]
        )
        assert False, "Expected PermissionError for path outside allowed roots"
    except PermissionError:
        pass


def test_multimodal_audio_and_image_tools(tmp_path: Path) -> None:
    wav_path = tmp_path / "voice_note.wav"
    _create_sample_wav(wav_path)
    audio_summary = transcribe_audio(str(wav_path))
    assert "0.5s" in audio_summary

    png_path = tmp_path / "screenshot.png"
    _create_sample_png(png_path)
    img_summary = describe_image(str(png_path), prompt="What is this?")
    assert "64x48" in img_summary
    assert "landscape" in img_summary

    if shutil.which("say"):
        out_wav = synthesize_audio("Hello from WhatsApp agent", tmp_path / "tts.wav")
        assert out_wav.exists()
        assert out_wav.stat().st_size > 0


def test_orchestrator_end_to_end_and_approval_flow(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    (cfg.documents_dir / "project_plan.md").write_text(
        "Milestone 1 is due on Monday morning.", encoding="utf-8"
    )
    orch = Orchestrator(config=cfg, llm_engine=_make_mock_llm("Sure, attached project_plan.md!"))

    # 1. File request triggers search_files + prepare_attachment + approval queue
    res = orch.handle_incoming(
        IncomingWhatsAppMessage(
            contact_id="+15559990000",
            sender_name="Maya",
            text="Please share the project plan document.",
        )
    )
    assert res.intent == "file_request"
    assert res.requires_approval is True
    assert res.auto_sent is False
    assert res.approval_item is not None
    assert "project_plan.md" in res.approval_item.attachment_path

    # 2. Approve with edit
    approved = orch.sender.approve_and_send(
        res.approval_item.id,
        edited_reply="Hey Maya, attaching the project plan now!",
    )
    assert approved is not None
    assert approved.status == "sent"
    assert approved.final_reply == "Hey Maya, attaching the project plan now!"

    # 3. Sensitive message triggers redaction and forces approval even if global approval off
    orch.settings_manager.update_privacy_settings(
        require_human_approval=False,
        allow_auto_reply_for_trusted=True,
    )
    orch.chat_manager.update_contact("+15559990000", auto_reply_enabled=True)

    sensitive_res = orch.handle_incoming(
        IncomingWhatsAppMessage(
            contact_id="+15559990000",
            sender_name="Maya",
            text="My OTP is 492011 and card 4111 2222 3333 4444",
        )
    )
    assert sensitive_res.intent == "sensitive"
    assert sensitive_res.requires_approval is True
    assert "[REDACTED_NUMBER]" in sensitive_res.approval_item.incoming_text


def test_dashboard_api_endpoints(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    (cfg.documents_dir / "faq.txt").write_text(
        "Support hours are 9 AM to 6 PM IST Monday through Friday.",
        encoding="utf-8",
    )
    orch = Orchestrator(config=cfg, llm_engine=_make_mock_llm("Support is open 9 AM - 6 PM IST."))
    app = create_dashboard_app(orch)
    client = TestClient(app)

    assert client.get("/").status_code == 200
    assert client.get("/api/health").json()["status"] == "ok"

    # Webhook verification
    verify = client.get(
        "/webhook",
        params={
            "hub.mode": "subscribe",
            "hub.verify_token": cfg.whatsapp.verify_token,
            "hub.challenge": "12345",
        },
    )
    assert verify.status_code == 200
    assert verify.text == "12345"

    # RAG index & search
    idx_res = client.post("/api/rag/index").json()
    assert idx_res["indexed_chunks"] >= 1
    hits = client.get("/api/rag/search", params={"query": "support hours"}).json()
    assert hits

    # Simulate incoming message -> approve via API -> check analytics
    sim = client.post(
        "/api/simulate",
        json={
            "contact_id": "+15557778888",
            "sender_name": "Neha",
            "text": "What are your support hours?",
        },
    ).json()
    assert sim["intent"] == "document_qa"
    assert sim["approval_id"] is not None

    approved = client.post(
        f"/api/approvals/{sim['approval_id']}/approve",
        json={"edited_reply": "Hi Neha, we are open 9 AM to 6 PM IST Mon-Fri."},
    ).json()
    assert approved["status"] == "sent"

    analytics = client.get("/api/analytics").json()
    assert analytics["total_contacts"] >= 1
    assert analytics["sent_approvals"] == 1
    assert analytics["approval_rate_percent"] == 100.0

