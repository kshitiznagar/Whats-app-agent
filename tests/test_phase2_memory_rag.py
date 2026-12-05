"""Tests for Phase 2 — Database, memory, personal style, and RAG."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from database.db import DatabaseManager
from database.models import ContactRecord, StyleProfile
from memory.conversation_memory import ConversationMemory
from memory.long_term_memory import LongTermMemory
from memory.vector_store import VectorStore
from models.embedding_model import EmbeddingModel
from rag.document_loader import DocumentLoader
from rag.embeddings import RAGEmbeddings
from rag.retriever import Retriever


def _build_minimal_pdf(text: str) -> bytes:
    """Create a valid minimal single-page PDF containing plain ASCII text."""
    safe_text = text.replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({safe_text}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream)} >> stream\n".encode("latin-1")
        + stream
        + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    header = b"%PDF-1.4\n"
    offsets = []
    body = bytearray(header)
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)
    xref_pos = len(body)
    body.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets:
        body.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    body.extend(
        f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return bytes(body)


def test_persisted_conversation_memory_and_json_export(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "agent.db")
    conv_dir = tmp_path / "conversations"

    mem = ConversationMemory(
        max_turns=5,
        contact_id="alice_1",
        db=db,
        conversations_dir=conv_dir,
    )
    mem.add_message("user", "Hey, are we still meeting at 5pm?")
    mem.add_message("assistant", "Yes, 5pm works great!")

    reloaded = ConversationMemory(
        max_turns=5,
        contact_id="alice_1",
        db=db,
        conversations_dir=conv_dir,
    )
    assert len(reloaded.get_messages()) == 2
    assert reloaded.get_messages()[0]["content"] == "Hey, are we still meeting at 5pm?"
    assert (conv_dir / "alice_1.json").exists()


def test_long_term_memory_facts_and_style(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "agent.db")
    ltm = LongTermMemory(db, style_profile_path=tmp_path / "style.json")

    db.upsert_contact(
        ContactRecord(
            contact_id="+15551112222",
            display_name="Riya",
            relationship="colleague",
            tone="concise",
            notes="Prefers bullet points",
        )
    )
    extracted = ltm.extract_and_store_facts(
        "+15551112222",
        "My name is Riya and I work at Acme Labs. I prefer morning meetings.",
    )
    assert len(extracted) >= 2

    ltm.save_style_profile(StyleProfile(persona_name="Kshitiz", tone="direct and warm"))
    ltm.add_style_example("Got it, I'll send the deck over in 10 mins.")

    context = ltm.build_contact_context("+15551112222")
    assert "Kshitiz" in context
    assert "Riya" in context
    assert "Prefers bullet points" in context
    assert "Got it, I'll send the deck over in 10 mins." in context


def test_rag_indexing_and_retrieval_with_txt_and_pdf(tmp_path: Path) -> None:
    docs_dir = tmp_path / "documents"
    docs_dir.mkdir()
    (docs_dir / "meeting_notes.md").write_text(
        "Project Orion launch is scheduled for Friday at 3 PM in Conference Room B.",
        encoding="utf-8",
    )
    (docs_dir / "travel_policy.pdf").write_bytes(
        _build_minimal_pdf("Flight reimbursement cap is 500 dollars per trip.")
    )

    loader = DocumentLoader(chunk_size=300, chunk_overlap=40)
    embedder = EmbeddingModel(backend="local", dim=256)
    store = VectorStore(tmp_path / "vector_db")
    rag = RAGEmbeddings(embedding_model=embedder, vector_store=store, loader=loader)

    indexed_count = rag.index_path(docs_dir)
    assert indexed_count >= 2

    # Reload VectorStore from disk to verify persistence
    reloaded_store = VectorStore(tmp_path / "vector_db")
    retriever = Retriever(embedding_model=embedder, vector_store=reloaded_store, top_k=2)

    hits_orion = retriever.retrieve("When is Project Orion launch?")
    assert hits_orion
    assert "Project Orion" in hits_orion[0]["text"]

    hits_pdf = retriever.retrieve("What is the flight reimbursement cap?")
    assert hits_pdf
    assert "500 dollars" in hits_pdf[0]["text"]

