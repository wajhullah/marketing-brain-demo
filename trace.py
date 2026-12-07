"""Observability — a local, SQLite-backed trace of every agent run.

Replaces LangSmith for this demo. Every node's inputs/outputs, every tool call,
LLM token counts, and per-step latency are written to a SQLite table and exposed
in the Streamlit UI (the "evaluation/tracing" requirement, satisfied without any
cloud service).

Table: trace_events(id, ts, thread_id, event_type, name, input, output,
                    token_count, latency_ms)
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any

EVENT_NODE_START = "node_start"
EVENT_NODE_END = "node_end"
EVENT_TOOL_CALL = "tool_call"
EVENT_LLM_CALL = "llm_call"


class TraceStore:
    def __init__(self, path: str = "trace.db") -> None:
        self._path = path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trace_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    thread_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    name TEXT NOT NULL,
                    input TEXT,
                    output TEXT,
                    token_count INTEGER,
                    latency_ms INTEGER
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_trace_thread ON trace_events(thread_id)"
            )
            self._conn.commit()

    def log(
        self,
        thread_id: str,
        event_type: str,
        name: str,
        input: Any = None,
        output: Any = None,
        token_count: int | None = None,
        latency_ms: int | None = None,
    ) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO trace_events
                    (ts, thread_id, event_type, name, input, output, token_count, latency_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    thread_id,
                    event_type,
                    name,
                    json.dumps(input, default=str) if input is not None else None,
                    json.dumps(output, default=str) if output is not None else None,
                    token_count,
                    latency_ms,
                ),
            )
            self._conn.commit()

    def events(
        self, thread_id: str | None = None, limit: int = 500
    ) -> list[dict[str, Any]]:
        """Return trace events, newest first (optionally for one thread)."""
        with self._lock:
            if thread_id:
                rows = self._conn.execute(
                    "SELECT * FROM trace_events WHERE thread_id = ? "
                    "ORDER BY id DESC LIMIT ?",
                    (thread_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM trace_events ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
        return [dict(row) for row in rows]

    def close(self) -> None:
        self._conn.close()
