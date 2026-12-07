"""Marketing Brain — shared, structured, queryable memory over SQLite.

This is the "shared memory" half of the Nas.com-style product: a store that any
agent (and the UI) can read from and write to, so that context and decisions
persist across runs instead of living in a single prompt.

Two record kinds for v1:
  * ``context``  — durable business context (brand voice, goals, KPIs such as
                   target ROAS) that every analysis run should recall.
  * ``decision`` — the decision log: what the agent proposed, who approved or
                   rejected it, and what actually happened.

Structured and queryable by design; no embeddings in v1 — ``recall(kind)``
returns the records for a kind as a list of dicts.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any

# Durable business context the demo seeds on first run. The agent reads
# ``kpis.target_roas`` out of this to decide whether a campaign is leaking.
DEFAULT_CONTEXT = {
    "brand": "NasDemo — a fictional subscription-commerce brand. The shared "
             "Marketing Brain mirrors Nas.com's product: one memory that every "
             "agent and the ops UI read from and write to.",
    "voice": "Clear, confident, benefit-led. No hype.",
    "goals": [
        "Grow new-customer conversions while protecting blended ROAS.",
        "Never let acquisition spend exceed the value it returns.",
    ],
    "kpis": {
        "target_roas": 3.0,
        "min_roas": 2.5,
        "max_weekly_spend_growth_pct": 20.0,
    },
}

CONTEXT_KIND = "context"
DECISION_KIND = "decision"


class MemoryStore:
    """A small SQLite-backed key-value store of structured JSON records."""

    def __init__(self, path: str = "brain.db") -> None:
        self._path = path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memory_kind ON memory(kind)"
            )
            self._conn.commit()

    def remember(self, kind: str, payload: dict[str, Any]) -> int:
        """Persist a structured record of ``kind`` and return its row id."""
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO memory (kind, payload, created_at) VALUES (?, ?, ?)",
                (kind, json.dumps(payload, default=str), now),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def recall(self, kind: str) -> list[dict[str, Any]]:
        """Return every record of ``kind`` as dicts, newest first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload, created_at FROM memory WHERE kind = ? ORDER BY id DESC",
                (kind,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            item = json.loads(row["payload"])
            item["_created_at"] = row["created_at"]
            out.append(item)
        return out

    def latest(self, kind: str) -> dict[str, Any] | None:
        """Return the most recent record of ``kind``, or None."""
        items = self.recall(kind)
        return items[0] if items else None

    def close(self) -> None:
        self._conn.close()
