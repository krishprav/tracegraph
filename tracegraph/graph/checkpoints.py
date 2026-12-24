"""Persistent SQLite and PostgreSQL checkpoint stores for StateGraph runs."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass
class Checkpoint:
    """Serialized snapshot of a graph execution at a specific step."""

    run_id: str
    thread_id: str
    step: int
    current_node: str
    status: str
    state: dict[str, Any]
    pending_interrupt: dict[str, Any] | None = None
    created_at: float = 0.0
    updated_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "thread_id": self.thread_id,
            "step": self.step,
            "current_node": self.current_node,
            "status": self.status,
            "state": self.state,
            "pending_interrupt": self.pending_interrupt,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@runtime_checkable
class CheckpointStore(Protocol):
    """Persistence interface for graph checkpoints."""

    def save(self, checkpoint: Checkpoint) -> None: ...

    def load_latest_by_run(self, run_id: str) -> Checkpoint | None: ...

    def load_latest_by_thread(self, thread_id: str) -> Checkpoint | None: ...

    def list_history(self, run_id: str) -> list[Checkpoint]: ...


class SQLiteCheckpointStore:
    """Thread-safe SQLite checkpoint store supporting file-backed and :memory: databases."""

    def __init__(self, db_path: str = "tracegraph_checkpoints.sqlite3") -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS graph_checkpoints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    thread_id TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    current_node TEXT NOT NULL,
                    status TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    pending_interrupt_json TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    UNIQUE(run_id, step)
                );
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cp_run_step "
                "ON graph_checkpoints(run_id, step DESC);"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cp_thread ON graph_checkpoints(thread_id, id DESC);"
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> Checkpoint:
        pending_raw = row["pending_interrupt_json"]
        return Checkpoint(
            run_id=row["run_id"],
            thread_id=row["thread_id"],
            step=int(row["step"]),
            current_node=row["current_node"],
            status=row["status"],
            state=json.loads(row["state_json"]),
            pending_interrupt=json.loads(pending_raw) if pending_raw else None,
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
        )

    def save(self, checkpoint: Checkpoint) -> None:
        now = time.time()
        created = checkpoint.created_at or now
        updated = now
        state_json = json.dumps(checkpoint.state, sort_keys=True)
        interrupt_json = (
            json.dumps(checkpoint.pending_interrupt, sort_keys=True)
            if checkpoint.pending_interrupt is not None
            else None
        )
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO graph_checkpoints (
                    run_id, thread_id, step, current_node, status,
                    state_json, pending_interrupt_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, step) DO UPDATE SET
                    current_node = excluded.current_node,
                    status = excluded.status,
                    state_json = excluded.state_json,
                    pending_interrupt_json = excluded.pending_interrupt_json,
                    updated_at = excluded.updated_at;
                """,
                (
                    checkpoint.run_id,
                    checkpoint.thread_id,
                    checkpoint.step,
                    checkpoint.current_node,
                    checkpoint.status,
                    state_json,
                    interrupt_json,
                    created,
                    updated,
                ),
            )
            self._conn.commit()

    def load_latest_by_run(self, run_id: str) -> Checkpoint | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM graph_checkpoints
                WHERE run_id = ?
                ORDER BY step DESC
                LIMIT 1;
                """,
                (run_id,),
            ).fetchone()
        return self._row_to_checkpoint(row) if row else None

    def load_latest_by_thread(self, thread_id: str) -> Checkpoint | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM graph_checkpoints
                WHERE thread_id = ?
                ORDER BY id DESC
                LIMIT 1;
                """,
                (thread_id,),
            ).fetchone()
        return self._row_to_checkpoint(row) if row else None

    def list_history(self, run_id: str) -> list[Checkpoint]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM graph_checkpoints
                WHERE run_id = ?
                ORDER BY step ASC;
                """,
                (run_id,),
            ).fetchall()
        return [self._row_to_checkpoint(row) for row in rows]


class PostgresCheckpointStore:
    """PostgreSQL checkpoint store matching db/schema.sql."""

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn

    def _connect(self) -> Any:
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:
            raise RuntimeError(
                "psycopg is required for PostgresCheckpointStore. "
                "Install with `uv sync --extra postgres`."
            ) from exc
        return psycopg.connect(self.dsn, row_factory=dict_row)

    @staticmethod
    def _row_to_checkpoint(row: dict[str, Any]) -> Checkpoint:
        return Checkpoint(
            run_id=row["run_id"],
            thread_id=row["thread_id"],
            step=int(row["step"]),
            current_node=row["current_node"],
            status=row["status"],
            state=dict(row["state"]),
            pending_interrupt=dict(row["pending_interrupt"]) if row["pending_interrupt"] else None,
            created_at=row["created_at"].timestamp() if row.get("created_at") else 0.0,
            updated_at=row["updated_at"].timestamp() if row.get("updated_at") else 0.0,
        )

    def save(self, checkpoint: Checkpoint) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO graph_checkpoints (
                    run_id, thread_id, step, current_node, status, state, pending_interrupt
                )
                VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s::jsonb)
                ON CONFLICT (run_id, step) DO UPDATE SET
                    current_node = EXCLUDED.current_node,
                    status = EXCLUDED.status,
                    state = EXCLUDED.state,
                    pending_interrupt = EXCLUDED.pending_interrupt,
                    updated_at = NOW();
                """,
                (
                    checkpoint.run_id,
                    checkpoint.thread_id,
                    checkpoint.step,
                    checkpoint.current_node,
                    checkpoint.status,
                    json.dumps(checkpoint.state),
                    json.dumps(checkpoint.pending_interrupt)
                    if checkpoint.pending_interrupt is not None
                    else None,
                ),
            )
            conn.commit()

    def load_latest_by_run(self, run_id: str) -> Checkpoint | None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT * FROM graph_checkpoints
                WHERE run_id = %s
                ORDER BY step DESC
                LIMIT 1;
                """,
                (run_id,),
            )
            row = cur.fetchone()
        return self._row_to_checkpoint(row) if row else None

    def load_latest_by_thread(self, thread_id: str) -> Checkpoint | None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT * FROM graph_checkpoints
                WHERE thread_id = %s
                ORDER BY id DESC
                LIMIT 1;
                """,
                (thread_id,),
            )
            row = cur.fetchone()
        return self._row_to_checkpoint(row) if row else None

    def list_history(self, run_id: str) -> list[Checkpoint]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT * FROM graph_checkpoints
                WHERE run_id = %s
                ORDER BY step ASC;
                """,
                (run_id,),
            )
            rows = cur.fetchall()
        return [self._row_to_checkpoint(r) for r in rows]
