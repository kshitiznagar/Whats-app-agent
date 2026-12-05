"""Dashboard usage and approval analytics (Phase 6)."""
from __future__ import annotations

from typing import Optional

from config import DB_PATH
from database.db import DatabaseManager
from memory.vector_store import VectorStore


class AnalyticsService:
    """Aggregates message, intent, latency, and approval metrics."""

    def __init__(
        self,
        db: DatabaseManager,
        vector_store: Optional[VectorStore] = None,
    ) -> None:
        self.db = db
        self.vector_store = vector_store

    def get_summary_metrics(self) -> dict:
        snapshot = self.db.get_analytics_snapshot()
        approvals = snapshot.get("approvals", {})
        sent = approvals.get("sent", 0)
        rejected = approvals.get("rejected", 0)
        pending = approvals.get("pending", 0)
        decided = sent + rejected
        approval_rate = round((sent / decided) * 100.0, 1) if decided > 0 else 0.0

        snapshot["pending_approvals"] = pending
        snapshot["sent_approvals"] = sent
        snapshot["rejected_approvals"] = rejected
        snapshot["approval_rate_percent"] = approval_rate
        snapshot["indexed_chunks"] = (
            self.vector_store.count if self.vector_store is not None else 0
        )
        return snapshot


def get_summary_metrics(db_path=DB_PATH) -> dict:
    """Convenience function returning analytics summary from SQLite."""
    db = DatabaseManager(db_path=db_path)
    return AnalyticsService(db).get_summary_metrics()
