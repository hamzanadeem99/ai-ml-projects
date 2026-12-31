"""Tickets, approval decisions and the audit trail.

SQLite is enough for one service instance and is easy to back up; the same interface can sit on
PostgreSQL when you scale out. Two properties matter for an approval workflow:

* ``claim`` moves a ticket from ``pending_approval`` to ``approved`` or ``rejected`` in one atomic
  UPDATE, so two people clicking Approve at the same time cannot both succeed (no double refund).
* ``audit_events`` is append-only: every draft, decision and execution result is recorded with who did
  it and when.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .models import TicketDraft
from .schemas import AuditEventOut, DecisionOut, TicketOut

SCHEMA = """
CREATE TABLE IF NOT EXISTS threads (
    thread_id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS tickets (
    id TEXT PRIMARY KEY, thread_id TEXT NOT NULL, requester_id TEXT NOT NULL, action_type TEXT NOT NULL,
    status TEXT NOT NULL, risk TEXT NOT NULL, title TEXT NOT NULL, summary TEXT NOT NULL,
    draft_json TEXT NOT NULL, decision_json TEXT, result_json TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS tickets_requester ON tickets (requester_id, created_at);
CREATE INDEX IF NOT EXISTS tickets_status ON tickets (status, created_at);
CREATE TABLE IF NOT EXISTS audit_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ticket_id TEXT NOT NULL, ts TEXT NOT NULL,
    actor TEXT NOT NULL, event TEXT NOT NULL, detail_json TEXT);
CREATE INDEX IF NOT EXISTS audit_ticket ON audit_events (ticket_id, id);
"""


class AuditStore:
    def __init__(self, path: Path | str, clock: Callable[[], datetime] | None = None):
        self._clock = clock or (lambda: datetime.now(UTC))
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            if str(path) != ":memory:":
                self._db.execute("PRAGMA journal_mode=WAL")
            self._db.executescript(SCHEMA)

    def _now(self) -> str:
        return self._clock().isoformat(timespec="seconds")

    # ---- threads -----------------------------------------------------------------------------
    def ensure_thread(self, thread_id: str, owner_id: str) -> bool:
        """Create the thread for its owner. Returns False when the thread belongs to someone else."""
        with self._lock:
            self._db.execute(
                "INSERT OR IGNORE INTO threads (thread_id, owner_id, created_at) VALUES (?, ?, ?)",
                (thread_id, owner_id, self._now()),
            )
            self._db.commit()
            row = self._db.execute("SELECT owner_id FROM threads WHERE thread_id = ?", (thread_id,)).fetchone()
        return row["owner_id"] == owner_id

    def thread_owner(self, thread_id: str) -> str | None:
        with self._lock:
            row = self._db.execute("SELECT owner_id FROM threads WHERE thread_id = ?", (thread_id,)).fetchone()
        return row["owner_id"] if row else None

    # ---- tickets -----------------------------------------------------------------------------
    def create_ticket(self, draft: TicketDraft, requester_id: str) -> None:
        now = self._now()
        with self._lock:
            self._db.execute(
                "INSERT INTO tickets (id, thread_id, requester_id, action_type, status, risk, title, summary,"
                " draft_json,"
                " created_at, updated_at) VALUES (?, ?, ?, ?, 'pending_approval', ?, ?, ?, ?, ?, ?)",
                (
                    draft.action_id,
                    draft.thread_id,
                    requester_id,
                    draft.action_type,
                    draft.risk,
                    draft.title,
                    draft.summary,
                    draft.model_dump_json(),
                    now,
                    now,
                ),
            )
            self._db.commit()
        self.add_event(draft.action_id, requester_id, "drafted", {"action_type": draft.action_type, "risk": draft.risk})

    @staticmethod
    def _ticket(row: sqlite3.Row) -> TicketOut:
        return TicketOut(
            id=row["id"],
            thread_id=row["thread_id"],
            action_type=row["action_type"],
            title=row["title"],
            summary=row["summary"],
            status=row["status"],
            risk=row["risk"],
            requester_id=row["requester_id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            draft=TicketDraft.model_validate_json(row["draft_json"]),
            decision=DecisionOut.model_validate_json(row["decision_json"]) if row["decision_json"] else None,
            result=json.loads(row["result_json"]) if row["result_json"] else None,
        )

    def get_ticket(self, ticket_id: str) -> TicketOut | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
        return self._ticket(row) if row else None

    def list_tickets(
        self, *, requester_id: str | None = None, status: str | None = None, limit: int = 100
    ) -> list[TicketOut]:
        clauses, params = [], []
        if requester_id is not None:
            clauses.append("requester_id = ?")
            params.append(requester_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._db.execute(
                f"SELECT * FROM tickets {where} ORDER BY created_at DESC, rowid DESC LIMIT ?", (*params, limit)
            ).fetchall()
        return [self._ticket(row) for row in rows]

    def claim(self, ticket_id: str, approver_id: str, decision: str, comment: str) -> bool:
        """Atomically record the decision. True only for the first caller; the ticket must be pending."""
        now = self._now()
        record = DecisionOut(decision=decision, approver_id=approver_id, comment=comment, decided_at=now)
        new_status = "approved" if decision == "approve" else "rejected"
        with self._lock:
            cursor = self._db.execute(
                "UPDATE tickets SET status = ?, decision_json = ?, updated_at = ?"
                " WHERE id = ? AND status = 'pending_approval'",
                (new_status, record.model_dump_json(), now, ticket_id),
            )
            self._db.commit()
            claimed = cursor.rowcount == 1
        if claimed:
            self.add_event(ticket_id, approver_id, new_status, {"comment": comment} if comment else {})
        return claimed

    def finish(self, ticket_id: str, status: str, result: dict[str, Any], actor: str = "system") -> None:
        with self._lock:
            self._db.execute(
                "UPDATE tickets SET status = ?, result_json = ?, updated_at = ? WHERE id = ?",
                (status, json.dumps(result), self._now(), ticket_id),
            )
            self._db.commit()
        self.add_event(ticket_id, actor, status, result)

    # ---- audit trail -------------------------------------------------------------------------
    def add_event(self, ticket_id: str, actor: str, event: str, detail: dict[str, Any] | None = None) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO audit_events (ticket_id, ts, actor, event, detail_json) VALUES (?, ?, ?, ?, ?)",
                (ticket_id, self._now(), actor, event, json.dumps(detail or {})),
            )
            self._db.commit()

    def events(self, ticket_id: str) -> list[AuditEventOut]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM audit_events WHERE ticket_id = ? ORDER BY id", (ticket_id,)
            ).fetchall()
        return [
            AuditEventOut(ts=r["ts"], actor=r["actor"], event=r["event"], detail=json.loads(r["detail_json"] or "{}"))
            for r in rows
        ]

    def close(self) -> None:
        with self._lock:
            self._db.close()
