"""FastAPI Web Dashboard & WhatsApp Webhook Server (Phase 3 & 6)."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel

from agent.orchestrator import Orchestrator
from dashboard.analytics import AnalyticsService
from database.models import StyleProfile
from whatsapp.message_listener import MessageListener


class SimulateRequest(BaseModel):
    contact_id: str
    text: str
    sender_name: Optional[str] = None
    attachment_path: str = ""


class ApprovalDecisionRequest(BaseModel):
    edited_reply: Optional[str] = None


class ContactUpdateRequest(BaseModel):
    display_name: Optional[str] = None
    relationship: Optional[str] = None
    tone: Optional[str] = None
    auto_reply_enabled: Optional[bool] = None
    blocked: Optional[bool] = None
    notes: Optional[str] = None


class FactCreateRequest(BaseModel):
    fact: str
    category: str = "general"


class PrivacyUpdateRequest(BaseModel):
    require_human_approval: Optional[bool] = None
    allow_auto_reply_for_trusted: Optional[bool] = None
    store_conversations: Optional[bool] = None
    redact_sensitive_info: Optional[bool] = None
    blocked_keywords: Optional[list[str]] = None


class StyleUpdateRequest(BaseModel):
    persona_name: Optional[str] = None
    tone: Optional[str] = None
    greeting_style: Optional[str] = None
    signoff_style: Optional[str] = None
    max_sentences: Optional[int] = None
    use_emojis: Optional[bool] = None


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>WhatsApp AI Agent Dashboard</title>
  <style>
    :root {
      --bg: #0f172a; --card: #1e293b; --muted: #94a3b8; --text: #f8fafc;
      --accent: #22c55e; --accent2: #38bdf8; --danger: #ef4444; --border: #334155;
    }
    * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); }
    header { padding: 16px 24px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; }
    header h1 { margin: 0; font-size: 18px; }
    .badge { background: rgba(34,197,94,.15); color: var(--accent); padding: 4px 10px; border-radius: 999px; font-size: 12px; }
    nav { display: flex; gap: 8px; padding: 12px 24px; border-bottom: 1px solid var(--border); flex-wrap: wrap; }
    nav button { background: var(--card); color: var(--text); border: 1px solid var(--border); padding: 8px 14px; border-radius: 8px; cursor: pointer; }
    nav button.active { background: var(--accent); color: #052e16; font-weight: 600; border-color: var(--accent); }
    main { max-width: 1100px; margin: 20px auto; padding: 0 20px 40px; }
    .panel { display: none; }
    .panel.active { display: block; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 16px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 14px; }
    .card h3 { margin-top: 0; font-size: 15px; }
    .stat-val { font-size: 26px; font-weight: 700; color: var(--accent2); }
    .muted { color: var(--muted); font-size: 13px; }
    input, textarea, select { width: 100%; padding: 8px 10px; margin: 6px 0 12px; border-radius: 6px; border: 1px solid var(--border); background: #0b1220; color: var(--text); }
    button.btn { background: var(--accent2); color: #082f49; border: none; padding: 8px 14px; border-radius: 6px; font-weight: 600; cursor: pointer; }
    button.btn-green { background: var(--accent); color: #052e16; }
    button.btn-red { background: var(--danger); color: #fff; }
    .row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
    .item { border: 1px solid var(--border); border-radius: 8px; padding: 12px; margin-bottom: 10px; background: #0b1220; }
    pre { white-space: pre-wrap; font-size: 12px; color: var(--muted); }
  </style>
</head>
<body>
  <header>
    <h1>WhatsApp AI Agent — Control Center</h1>
    <span class="badge" id="model-badge">Local Agent Ready</span>
  </header>
  <nav>
    <button class="active" onclick="showTab('approvals', this)">Simulator & Approvals</button>
    <button onclick="showTab('contacts', this)">Contacts & Logs</button>
    <button onclick="showTab('rag', this)">Knowledge Base (RAG)</button>
    <button onclick="showTab('settings', this)">Style & Privacy</button>
    <button onclick="showTab('analytics', this)">Analytics</button>
  </nav>
  <main>
    <section id="approvals" class="panel active">
      <div class="card">
        <h3>Simulate Incoming WhatsApp Message</h3>
        <div class="row">
          <div style="flex:1"><label class="muted">Contact ID / Phone</label><input id="sim-contact" value="+15550101" /></div>
          <div style="flex:1"><label class="muted">Display Name</label><input id="sim-name" value="Alex" /></div>
        </div>
        <label class="muted">Message Text</label>
        <textarea id="sim-text" rows="2" placeholder="Hey, can you summarize our project notes?"></textarea>
        <label class="muted">Optional Attachment (PDF, Image, Audio, Text)</label>
        <input type="file" id="sim-file" />
        <button class="btn btn-green" onclick="simulateMessage()">Process Incoming Message</button>
        <div id="sim-status" class="muted" style="margin-top:8px"></div>
      </div>
      <div class="card">
        <div class="row" style="justify-content:space-between">
          <h3>Reply Approval Queue</h3>
          <button class="btn" onclick="loadApprovals()">Refresh</button>
        </div>
        <div id="approval-list"></div>
      </div>
    </section>

    <section id="contacts" class="panel">
      <div class="card">
        <h3>Add / Update Contact</h3>
        <div class="row">
          <div style="flex:1"><input id="c-id" placeholder="Contact ID (+15550101)" /></div>
          <div style="flex:1"><input id="c-name" placeholder="Display Name" /></div>
          <div style="flex:1"><input id="c-tone" placeholder="Tone (friendly / formal)" value="friendly" /></div>
        </div>
        <div class="row">
          <label><input type="checkbox" id="c-auto" style="width:auto" /> Auto-reply trusted</label>
          <label><input type="checkbox" id="c-blocked" style="width:auto" /> Blocked</label>
          <button class="btn btn-green" onclick="saveContact()">Save Contact</button>
        </div>
      </div>
      <div class="card">
        <h3>Contacts & Conversation History</h3>
        <div id="contact-list"></div>
        <div id="chat-log" class="item" style="display:none"></div>
      </div>
    </section>

    <section id="rag" class="panel">
      <div class="card">
        <h3>Knowledge Base Indexing & Search</h3>
        <div class="row">
          <button class="btn btn-green" onclick="indexDocs()">Re-Index data/documents/</button>
          <input id="rag-query" placeholder="Search indexed documents..." style="flex:1; margin:0" />
          <button class="btn" onclick="searchRag()">Search</button>
        </div>
        <div id="rag-results" style="margin-top:12px"></div>
      </div>
    </section>

    <section id="settings" class="panel">
      <div class="card">
        <h3>Personal Writing Style</h3>
        <div class="row">
          <div style="flex:1"><label class="muted">Persona Name</label><input id="st-name" /></div>
          <div style="flex:1"><label class="muted">Tone</label><input id="st-tone" /></div>
          <div style="flex:1"><label class="muted">Max Sentences</label><input id="st-max" type="number" /></div>
        </div>
        <button class="btn btn-green" onclick="saveStyle()">Save Style</button>
      </div>
      <div class="card">
        <h3>Privacy Controls</h3>
        <label><input type="checkbox" id="pr-approval" style="width:auto" /> Require human approval before sending</label><br/>
        <label><input type="checkbox" id="pr-auto" style="width:auto" /> Allow auto-reply for trusted contacts (when global approval is off)</label><br/>
        <label><input type="checkbox" id="pr-store" style="width:auto" /> Store conversation history</label><br/>
        <label><input type="checkbox" id="pr-redact" style="width:auto" /> Redact sensitive numbers in logs</label><br/><br/>
        <button class="btn btn-green" onclick="savePrivacy()">Save Privacy Settings</button>
      </div>
    </section>

    <section id="analytics" class="panel">
      <div class="grid" id="analytics-cards"></div>
      <div class="card"><h3>Intent Distribution</h3><pre id="analytics-intents"></pre></div>
    </section>
  </main>

  <script>
    function showTab(id, btn) {
      document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('nav button').forEach(b => b.classList.remove('active'));
      document.getElementById(id).classList.add('active');
      btn.classList.add('active');
      if (id === 'approvals') loadApprovals();
      if (id === 'contacts') loadContacts();
      if (id === 'settings') loadSettings();
      if (id === 'analytics') loadAnalytics();
    }

    async function simulateMessage() {
      const statusEl = document.getElementById('sim-status');
      statusEl.textContent = 'Running agent pipeline...';
      const form = new FormData();
      form.append('contact_id', document.getElementById('sim-contact').value);
      form.append('sender_name', document.getElementById('sim-name').value);
      form.append('text', document.getElementById('sim-text').value);
      const fileInput = document.getElementById('sim-file');
      if (fileInput.files.length > 0) form.append('file', fileInput.files[0]);
      const res = await fetch('/api/simulate/upload', { method: 'POST', body: form });
      const data = await res.json();
      statusEl.textContent = `Intent: ${data.intent} | Auto-sent: ${data.auto_sent} | Latency: ${data.latency_seconds.toFixed(2)}s`;
      loadApprovals();
    }

    async function loadApprovals() {
      const res = await fetch('/api/approvals');
      const items = await res.json();
      const el = document.getElementById('approval-list');
      if (!items.length) { el.innerHTML = '<p class="muted">No items in queue yet.</p>'; return; }
      el.innerHTML = items.map(it => `
        <div class="item">
          <div class="row" style="justify-content:space-between">
            <strong>${it.contact_id}</strong>
            <span class="badge">${it.status.toUpperCase()} (${it.intent || 'chat'})</span>
          </div>
          <p class="muted">Incoming: ${it.incoming_text}</p>
          <textarea id="draft-${it.id}" rows="2">${it.edited_reply || it.draft_reply}</textarea>
          ${it.attachment_path ? `<p class="muted">Attachment: ${it.attachment_path}</p>` : ''}
          ${it.status === 'pending' ? `
            <div class="row">
              <button class="btn btn-green" onclick="approveItem(${it.id})">Approve & Send</button>
              <button class="btn btn-red" onclick="rejectItem(${it.id})">Reject</button>
            </div>` : ''}
        </div>
      `).join('');
    }

    async function approveItem(id) {
      const edited_reply = document.getElementById(`draft-${id}`).value;
      await fetch(`/api/approvals/${id}/approve`, {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ edited_reply })
      });
      loadApprovals();
    }

    async function rejectItem(id) {
      await fetch(`/api/approvals/${id}/reject`, { method: 'POST' });
      loadApprovals();
    }

    async function saveContact() {
      const id = document.getElementById('c-id').value.trim();
      if (!id) return;
      await fetch(`/api/contacts/${encodeURIComponent(id)}`, {
        method: 'PUT', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          display_name: document.getElementById('c-name').value || id,
          tone: document.getElementById('c-tone').value,
          auto_reply_enabled: document.getElementById('c-auto').checked,
          blocked: document.getElementById('c-blocked').checked
        })
      });
      loadContacts();
    }

    async function loadContacts() {
      const res = await fetch('/api/contacts');
      const contacts = await res.json();
      const el = document.getElementById('contact-list');
      el.innerHTML = contacts.map(c => `
        <div class="item row" style="justify-content:space-between">
          <div><strong>${c.display_name}</strong> <span class="muted">(${c.contact_id}) · tone: ${c.tone} · auto: ${c.auto_reply_enabled}</span></div>
          <button class="btn" onclick="viewLogs('${c.contact_id}')">View Logs</button>
        </div>
      `).join('') || '<p class="muted">No contacts yet.</p>';
    }

    async function viewLogs(cid) {
      const res = await fetch(`/api/contacts/${encodeURIComponent(cid)}/messages`);
      const msgs = await res.json();
      const box = document.getElementById('chat-log');
      box.style.display = 'block';
      box.innerHTML = `<h4>Logs for ${cid}</h4>` + (msgs.map(m => `<p><strong>${m.role}:</strong> ${m.content}</p>`).join('') || '<p class="muted">Empty</p>');
    }

    async function indexDocs() {
      const res = await fetch('/api/rag/index', { method: 'POST' });
      const data = await res.json();
      document.getElementById('rag-results').innerHTML = `<p class="muted">Indexed ${data.indexed_chunks} chunk(s). Total vectors: ${data.total_vectors}</p>`;
    }

    async function searchRag() {
      const q = document.getElementById('rag-query').value;
      const res = await fetch(`/api/rag/search?query=${encodeURIComponent(q)}`);
      const hits = await res.json();
      document.getElementById('rag-results').innerHTML = hits.map(h => `
        <div class="item"><strong>${h.metadata.filename || 'doc'}</strong> (${h.score.toFixed(3)})<p>${h.text}</p></div>
      `).join('') || '<p class="muted">No matching chunks found.</p>';
    }

    async function loadSettings() {
      const [sRes, pRes] = await Promise.all([fetch('/api/style'), fetch('/api/privacy')]);
      const style = await sRes.json();
      const priv = await pRes.json();
      document.getElementById('st-name').value = style.persona_name;
      document.getElementById('st-tone').value = style.tone;
      document.getElementById('st-max').value = style.max_sentences;
      document.getElementById('pr-approval').checked = priv.require_human_approval;
      document.getElementById('pr-auto').checked = priv.allow_auto_reply_for_trusted;
      document.getElementById('pr-store').checked = priv.store_conversations;
      document.getElementById('pr-redact').checked = priv.redact_sensitive_info;
    }

    async function saveStyle() {
      await fetch('/api/style', {
        method: 'PUT', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          persona_name: document.getElementById('st-name').value,
          tone: document.getElementById('st-tone').value,
          max_sentences: parseInt(document.getElementById('st-max').value || '3', 10)
        })
      });
      alert('Style updated.');
    }

    async function savePrivacy() {
      await fetch('/api/privacy', {
        method: 'PUT', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          require_human_approval: document.getElementById('pr-approval').checked,
          allow_auto_reply_for_trusted: document.getElementById('pr-auto').checked,
          store_conversations: document.getElementById('pr-store').checked,
          redact_sensitive_info: document.getElementById('pr-redact').checked
        })
      });
      alert('Privacy settings updated.');
    }

    async function loadAnalytics() {
      const res = await fetch('/api/analytics');
      const a = await res.json();
      document.getElementById('analytics-cards').innerHTML = `
        <div class="card"><div class="muted">Contacts</div><div class="stat-val">${a.total_contacts}</div></div>
        <div class="card"><div class="muted">Messages</div><div class="stat-val">${a.total_messages}</div></div>
        <div class="card"><div class="muted">Pending Approvals</div><div class="stat-val">${a.pending_approvals}</div></div>
        <div class="card"><div class="muted">Approval Rate</div><div class="stat-val">${a.approval_rate_percent}%</div></div>
        <div class="card"><div class="muted">Avg Latency</div><div class="stat-val">${a.avg_latency_seconds}s</div></div>
        <div class="card"><div class="muted">Indexed Chunks</div><div class="stat-val">${a.indexed_chunks}</div></div>
      `;
      document.getElementById('analytics-intents').textContent = JSON.stringify(a.intents, null, 2);
    }

    loadApprovals();
  </script>
</body>
</html>
"""


def create_dashboard_app(orchestrator: Optional[Orchestrator] = None) -> FastAPI:
    """Build the FastAPI application serving the dashboard, API, and WhatsApp webhook."""
    orch = orchestrator or Orchestrator()
    listener = MessageListener(
        on_message=orch.handle_incoming,
        attachment_handler=None,
    )
    listener.attachment_handler.attachments_dir = orch.config.attachments_dir
    analytics = AnalyticsService(db=orch.db, vector_store=orch.vector_store)

    app = FastAPI(title="WHATSAPP-AI-AGENT Dashboard", version="1.0.0")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return DASHBOARD_HTML

    @app.get("/api/health")
    def health() -> dict:
        return {
            "status": "ok",
            "model": orch.config.llm.model_name,
            "device": orch.llm_engine.device,
            "vectors": orch.vector_store.count,
        }

    # ------------------------------------------------------------------
    # WhatsApp Cloud API Webhook (Phase 3)
    # ------------------------------------------------------------------
    @app.get("/webhook")
    def verify_webhook(
        hub_mode: str = Query("", alias="hub.mode"),
        hub_verify_token: str = Query("", alias="hub.verify_token"),
        hub_challenge: str = Query("", alias="hub.challenge"),
    ):
        if (
            hub_mode == "subscribe"
            and hub_verify_token == orch.config.whatsapp.verify_token
        ):
            return PlainTextResponse(hub_challenge)
        raise HTTPException(status_code=403, detail="Invalid verify token")

    @app.post("/webhook")
    def receive_webhook(payload: dict) -> dict:
        results = listener.process_webhook_payload(payload)
        return {
            "processed": len(results),
            "results": [
                {
                    "contact_id": r.contact_id,
                    "intent": r.intent,
                    "auto_sent": r.auto_sent,
                    "approval_id": r.approval_item.id if r.approval_item else None,
                }
                for r in results
            ],
        }

    # ------------------------------------------------------------------
    # Message Simulation & Approval Queue
    # ------------------------------------------------------------------
    @app.post("/api/simulate")
    def simulate_json(req: SimulateRequest) -> dict:
        res = listener.receive_local_message(
            contact_id=req.contact_id,
            text=req.text,
            sender_name=req.sender_name,
            attachment_path=req.attachment_path,
        )
        return {
            "contact_id": res.contact_id,
            "intent": res.intent,
            "plan": res.plan,
            "draft_reply": res.draft_reply,
            "requires_approval": res.requires_approval,
            "auto_sent": res.auto_sent,
            "blocked": res.blocked,
            "latency_seconds": res.latency_seconds,
            "approval_id": res.approval_item.id if res.approval_item else None,
        }

    @app.post("/api/simulate/upload")
    async def simulate_upload(
        contact_id: str = Form(...),
        text: str = Form(""),
        sender_name: str = Form(""),
        file: Optional[UploadFile] = File(None),
    ) -> dict:
        saved_path = ""
        if file is not None and file.filename:
            orch.config.attachments_dir.mkdir(parents=True, exist_ok=True)
            dest = orch.config.attachments_dir / Path(file.filename).name
            dest.write_bytes(await file.read())
            saved_path = str(dest)

        res = listener.receive_local_message(
            contact_id=contact_id,
            text=text,
            sender_name=sender_name or contact_id,
            attachment_path=saved_path,
        )
        return {
            "contact_id": res.contact_id,
            "intent": res.intent,
            "plan": res.plan,
            "draft_reply": res.draft_reply,
            "requires_approval": res.requires_approval,
            "auto_sent": res.auto_sent,
            "blocked": res.blocked,
            "latency_seconds": res.latency_seconds,
            "approval_id": res.approval_item.id if res.approval_item else None,
        }

    @app.get("/api/approvals")
    def list_approvals(status: Optional[str] = None) -> list[dict]:
        return [asdict(item) for item in orch.db.list_approvals(status=status)]

    @app.post("/api/approvals/{item_id}/approve")
    def approve_item(item_id: int, req: ApprovalDecisionRequest) -> dict:
        privacy = orch.settings_manager.get_privacy_settings()
        updated = orch.sender.approve_and_send(
            item_id=item_id,
            edited_reply=req.edited_reply,
            store_conversation=privacy.store_conversations,
        )
        if not updated:
            raise HTTPException(status_code=404, detail="Approval item not found")
        return asdict(updated)

    @app.post("/api/approvals/{item_id}/reject")
    def reject_item(item_id: int) -> dict:
        updated = orch.sender.reject_reply(item_id)
        if not updated:
            raise HTTPException(status_code=404, detail="Approval item not found")
        return asdict(updated)

    # ------------------------------------------------------------------
    # Contacts, Logs, Facts
    # ------------------------------------------------------------------
    @app.get("/api/contacts")
    def list_contacts() -> list[dict]:
        return [asdict(c) for c in orch.db.list_contacts()]

    @app.put("/api/contacts/{contact_id}")
    def upsert_contact(contact_id: str, req: ContactUpdateRequest) -> dict:
        updated = orch.chat_manager.update_contact(
            contact_id=contact_id,
            display_name=req.display_name,
            relationship=req.relationship,
            tone=req.tone,
            auto_reply_enabled=req.auto_reply_enabled,
            blocked=req.blocked,
            notes=req.notes,
        )
        return asdict(updated)

    @app.get("/api/contacts/{contact_id}/messages")
    def get_contact_messages(contact_id: str, limit: int = 50) -> list[dict]:
        return [asdict(m) for m in orch.db.get_messages(contact_id, limit=limit)]

    @app.get("/api/contacts/{contact_id}/facts")
    def get_contact_facts(contact_id: str) -> list[dict]:
        return [asdict(f) for f in orch.long_term_memory.get_facts(contact_id)]

    @app.post("/api/contacts/{contact_id}/facts")
    def add_contact_fact(contact_id: str, req: FactCreateRequest) -> dict:
        saved = orch.long_term_memory.save_fact(
            contact_id, req.fact, category=req.category
        )
        return asdict(saved)

    # ------------------------------------------------------------------
    # RAG, Style, Privacy, Analytics
    # ------------------------------------------------------------------
    @app.post("/api/rag/index")
    def index_rag() -> dict:
        indexed = orch.retriever.indexer.index_path(orch.config.documents_dir)
        return {
            "indexed_chunks": indexed,
            "total_vectors": orch.vector_store.count,
        }

    @app.get("/api/rag/search")
    def search_rag(query: str, top_k: int = 4) -> list[dict]:
        return orch.retriever.retrieve(query, top_k=top_k)

    @app.get("/api/style")
    def get_style() -> dict:
        return asdict(orch.long_term_memory.style_profile)

    @app.put("/api/style")
    def update_style(req: StyleUpdateRequest) -> dict:
        data = asdict(orch.long_term_memory.style_profile)
        for key, value in req.model_dump(exclude_none=True).items():
            data[key] = value
        saved = orch.long_term_memory.save_style_profile(StyleProfile(**data))
        return asdict(saved)

    @app.get("/api/privacy")
    def get_privacy() -> dict:
        return asdict(orch.settings_manager.get_privacy_settings())

    @app.put("/api/privacy")
    def update_privacy(req: PrivacyUpdateRequest) -> dict:
        updated = orch.settings_manager.update_privacy_settings(
            **req.model_dump(exclude_none=True)
        )
        orch.refresh_privacy_settings()
        return asdict(updated)

    @app.get("/api/analytics")
    def get_analytics() -> dict:
        return analytics.get_summary_metrics()

    return app

