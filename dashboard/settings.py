"""Dashboard privacy and runtime settings (Phase 6)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

from config import DOCUMENTS_DIR
from database.db import DatabaseManager


@dataclass
class PrivacySettings:
    """User-configurable privacy and reply-approval controls."""

    require_human_approval: bool = True
    allow_auto_reply_for_trusted: bool = False
    store_conversations: bool = True
    redact_sensitive_info: bool = True
    blocked_keywords: list[str] = field(
        default_factory=lambda: ["password", "otp", "pin", "cvv", "bank account", "ssn"]
    )
    allowed_search_dirs: list[str] = field(
        default_factory=lambda: [str(DOCUMENTS_DIR)]
    )


class SettingsManager:
    """Loads and persists PrivacySettings in SQLite."""

    KEY = "privacy_settings"

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def get_privacy_settings(self) -> PrivacySettings:
        stored = self.db.get_setting(self.KEY)
        if not isinstance(stored, dict):
            defaults = PrivacySettings()
            self.save_privacy_settings(defaults)
            return defaults
        return PrivacySettings(**stored)

    def save_privacy_settings(
        self, settings: PrivacySettings
    ) -> PrivacySettings:
        self.db.set_setting(self.KEY, asdict(settings))
        return settings

    def update_privacy_settings(self, **updates) -> PrivacySettings:
        current = self.get_privacy_settings()
        data = asdict(current)
        for key, value in updates.items():
            if key in data and value is not None:
                data[key] = value
        updated = PrivacySettings(**data)
        return self.save_privacy_settings(updated)
