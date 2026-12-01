"""SQLite store for decision traces (the audit trail)."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable, Optional

from .schema import DecisionTrace

SCHEMA = """
CREATE TABLE IF NOT EXISTS traces (
    trace_id        TEXT PRIMARY KEY,
    application_id  TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    decision        TEXT,
    p_default       REAL,
    evidence_quality REAL,
    confidence      REAL,
    n_conflicts     INTEGER,
    defaulted       INTEGER,
    correct         INTEGER,
    batch           INTEGER,
    trace_json      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_app ON traces(application_id);
"""


class TraceStore:
    def __init__(self, path: Path | str = "data/traces.db") -> None:
        self.path = str(path)
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def save(self, trace: DecisionTrace, batch: Optional[int] = None) -> None:
        o = trace.outcome
        u = trace.uncertainty
        with self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO traces VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (trace.trace_id, trace.application_id, trace.created_at.isoformat(),
                 trace.decision.value if trace.decision else None,
                 u.adjusted_probability if u.adjusted_probability is not None else u.model_probability,
                 u.evidence_quality, u.final_confidence,
                 len(trace.conflicts),
                 None if o is None else int(o.defaulted),
                 None if o is None or o.decision_was_correct is None else int(o.decision_was_correct),
                 batch, trace.model_dump_json()),
            )

    def save_many(self, traces: Iterable[DecisionTrace], batch: Optional[int] = None) -> None:
        for t in traces:
            self.save(t, batch)

    def get(self, trace_id: str) -> Optional[DecisionTrace]:
        with self._conn() as c:
            row = c.execute("SELECT trace_json FROM traces WHERE trace_id=?", (trace_id,)).fetchone()
        return DecisionTrace.model_validate_json(row[0]) if row else None

    def latest_for(self, application_id: str) -> Optional[DecisionTrace]:
        with self._conn() as c:
            row = c.execute("SELECT trace_json FROM traces WHERE application_id=? "
                            "ORDER BY created_at DESC LIMIT 1", (application_id,)).fetchone()
        return DecisionTrace.model_validate_json(row[0]) if row else None

    def query(self, sql: str, params: tuple = ()) -> list[tuple]:
        with self._conn() as c:
            return c.execute(sql, params).fetchall()
