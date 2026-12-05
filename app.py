"""Application entry point for WHATSAPP-AI-AGENT (Phases 1-6)."""
from __future__ import annotations

import argparse
import json
from typing import Optional

from config import AppConfig, LLMConfig
from dashboard.chat_interface import ChatInterface
from models.llm_engine import LocalLLMEngine


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="WHATSAPP-AI-AGENT — Local Multimodal WhatsApp AI Assistant"
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Run a single prompt and exit instead of launching interactive chat.",
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Launch the Phase 6 Web Dashboard & WhatsApp Webhook server.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Dashboard server host (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Dashboard server port (default: 8000).",
    )
    parser.add_argument(
        "--simulate",
        nargs=2,
        metavar=("CONTACT_ID", "MESSAGE"),
        default=None,
        help="Simulate one incoming WhatsApp message through the full agent pipeline.",
    )
    parser.add_argument(
        "--attachment",
        type=str,
        default="",
        help="Optional local attachment path used with --simulate.",
    )
    parser.add_argument(
        "--index-docs",
        action="store_true",
        help="Index all supported files in data/documents/ for RAG and exit.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Hugging Face model ID or local path (overrides config.py).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["auto", "mps", "cuda", "cpu"],
        help="Inference device (default: auto).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Maximum number of generated tokens per reply.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (0 for greedy decoding).",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable token streaming in interactive mode.",
    )
    return parser.parse_args(argv)


def build_config_from_args(args: argparse.Namespace) -> AppConfig:
    llm_cfg = LLMConfig()
    if args.model is not None:
        llm_cfg.model_name = args.model
    if args.device is not None:
        llm_cfg.device = args.device
    if args.max_tokens is not None:
        llm_cfg.max_new_tokens = args.max_tokens
    if args.temperature is not None:
        llm_cfg.temperature = args.temperature

    cfg = AppConfig(llm=llm_cfg)
    if args.host is not None:
        cfg.dashboard.host = args.host
    if args.port is not None:
        cfg.dashboard.port = args.port
    return cfg


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    config = build_config_from_args(args)
    config.ensure_directories()

    if args.index_docs:
        from agent.orchestrator import Orchestrator

        orch = Orchestrator(config=config)
        indexed = orch.retriever.indexer.index_path(config.documents_dir)
        print(
            f"Indexed {indexed} chunk(s) from {config.documents_dir}. "
            f"Total vectors: {orch.vector_store.count}."
        )
        return 0

    if args.dashboard:
        import uvicorn

        from agent.orchestrator import Orchestrator
        from dashboard.web_app import create_dashboard_app

        orch = Orchestrator(config=config)
        web_app = create_dashboard_app(orch)
        print(
            f"Starting WhatsApp AI Agent Dashboard on "
            f"http://{config.dashboard.host}:{config.dashboard.port}"
        )
        uvicorn.run(web_app, host=config.dashboard.host, port=config.dashboard.port)
        return 0

    if args.simulate is not None:
        from agent.orchestrator import Orchestrator
        from whatsapp.message_listener import MessageListener

        contact_id, text = args.simulate
        orch = Orchestrator(config=config)
        listener = MessageListener(on_message=orch.handle_incoming)
        res = listener.receive_local_message(
            contact_id=contact_id,
            text=text,
            attachment_path=args.attachment,
        )
        print(
            json.dumps(
                {
                    "contact_id": res.contact_id,
                    "intent": res.intent,
                    "plan": res.plan,
                    "draft_reply": res.draft_reply,
                    "requires_approval": res.requires_approval,
                    "auto_sent": res.auto_sent,
                    "approval_id": res.approval_item.id if res.approval_item else None,
                    "latency_seconds": round(res.latency_seconds, 3),
                },
                indent=2,
            )
        )
        return 0

    engine = LocalLLMEngine(config.llm)
    if args.prompt is not None:
        engine.load()
        result = engine.generate_reply(
            [
                {"role": "system", "content": config.llm.system_prompt},
                {"role": "user", "content": args.prompt},
            ]
        )
        print(result.text)
        return 0

    interface = ChatInterface(engine=engine, stream=not args.no_stream)
    interface.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
