"""SQLite-backed persistent asynchronous job ledger for FigDock.

Features:
  - WAL-mode SQLite persistence across process restarts (never loses docking/co-folding provenance).
  - Deterministic SHA-256 input fingerprinting for reproducibility & deduplication.
  - Thread-safe status lifecycle (`queued -> running -> done | failed | canceled | exported_remote`).
  - Live progress updates, bounded log tail, cancellation flags, and background worker execution.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import traceback
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

JobStatus = Literal["queued", "running", "done", "failed", "canceled", "interrupted", "exported_remote"]

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    job_type TEXT NOT NULL,
    engine_name TEXT NOT NULL,
    engine_version TEXT NOT NULL,
    backend_mode TEXT NOT NULL,
    status TEXT NOT NULL,
    progress REAL NOT NULL DEFAULT 0.0,
    input_sha256 TEXT NOT NULL,
    params_json TEXT NOT NULL,
    result_json TEXT,
    error_message TEXT,
    log_tail TEXT NOT NULL DEFAULT '',
    output_dir TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
"""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def compute_input_fingerprint(payload: Any) -> str:
    """Compute a stable SHA-256 fingerprint for any JSON-serializable job parameter payload."""
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=True, default=str).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


@dataclass
class JobRecord:
    job_id: str
    job_type: str
    engine_name: str
    engine_version: str
    backend_mode: str
    status: str
    progress: float
    input_sha256: str
    params: dict[str, Any]
    result: dict[str, Any] | None
    error_message: str | None
    log_tail: str
    output_dir: str | None
    created_at: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class JobStore:
    """Thread-safe SQLite job ledger + background worker executor."""

    def __init__(self, db_path: Path | None = None, max_workers: int = 2) -> None:
        if db_path is None:
            default_dir = Path.home() / ".figdock"
            default_dir.mkdir(parents=True, exist_ok=True)
            db_path = default_dir / "jobs.sqlite"
        else:
            db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self._lock = threading.RLock()
        self._local = threading.local()
        self._all_conns: list[sqlite3.Connection] = []
        self._cancel_flags: dict[str, threading.Event] = {}
        self._executor = ThreadPoolExecutor(max_workers=max(1, max_workers), thread_name_prefix="figdock-job")
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            self._local.conn = conn
            with self._lock:
                self._all_conns.append(conn)
        return conn

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            with conn:
                conn.executescript(_SCHEMA_SQL)
                # Mark orphaned jobs from a previous restart as `interrupted` (resumable via params + input_sha256!)
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'interrupted',
                        error_message = 'Interrupted by server restart; parameters and input_sha256 preserved for resume.',
                        updated_at = ?
                    WHERE status IN ('queued', 'running')
                    """,
                    (_utc_now(),),
                )

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> JobRecord:
        return JobRecord(
            job_id=str(row["job_id"]),
            job_type=str(row["job_type"]),
            engine_name=str(row["engine_name"]),
            engine_version=str(row["engine_version"]),
            backend_mode=str(row["backend_mode"]),
            status=str(row["status"]),
            progress=float(row["progress"]),
            input_sha256=str(row["input_sha256"]),
            params=json.loads(row["params_json"]) if row["params_json"] else {},
            result=json.loads(row["result_json"]) if row["result_json"] else None,
            error_message=row["error_message"],
            log_tail=str(row["log_tail"] or ""),
            output_dir=row["output_dir"],
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def create_job(
        self,
        *,
        job_type: str,
        engine_name: str,
        engine_version: str = "unknown",
        backend_mode: str = "local_cpu",
        params: dict[str, Any] | None = None,
        output_dir: str | None = None,
        status: JobStatus = "queued",
    ) -> JobRecord:
        job_id = f"fd_{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        p = params or {}
        fp = compute_input_fingerprint({"job_type": job_type, "engine": engine_name, "params": p})
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, job_type, engine_name, engine_version, backend_mode, status,
                    progress, input_sha256, params_json, result_json, error_message,
                    log_tail, output_dir, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, '', ?, ?, ?)
                """,
                (
                    job_id,
                    job_type,
                    engine_name,
                    engine_version,
                    backend_mode,
                    status,
                    0.0,
                    fp,
                    json.dumps(p, ensure_ascii=False, default=str),
                    output_dir,
                    now,
                    now,
                ),
            )
            self._cancel_flags[job_id] = threading.Event()
        rec = self.get_job(job_id)
        if rec is None:
            raise RuntimeError(f"Failed to persist job {job_id}")
        return rec

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            return self._row_to_record(row) if row is not None else None

    def list_jobs(self, limit: int = 50, status: str | None = None) -> list[JobRecord]:
        lim = max(1, min(limit, 500))
        with self._lock, self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM jobs WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                    (status, lim),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?",
                    (lim,),
                ).fetchall()
            return [self._row_to_record(r) for r in rows]

    def list_resumable_jobs(self, limit: int = 50) -> list[JobRecord]:
        """Return jobs interrupted by restart whose saved params & SHA-256 fingerprint allow deterministic replay."""
        return self.list_jobs(limit=limit, status="interrupted")

    def has_active_jobs(self) -> bool:
        """Return True if any job in this store is currently queued or running."""
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COUNT(1) AS cnt FROM jobs WHERE status IN ('queued', 'running')").fetchone()
            return bool(row and int(row["cnt"]) > 0)

    def update_job(
        self,
        job_id: str,
        *,
        status: JobStatus | None = None,
        progress: float | None = None,
        result: dict[str, Any] | None = None,
        error_message: str | None = None,
        append_log: str | None = None,
        output_dir: str | None = None,
        respect_canceled: bool = False,
    ) -> JobRecord | None:
        with self._lock, self._connect() as conn:
            existing = conn.execute("SELECT status, log_tail FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if existing is None:
                return None
            # Atomic cancel-vs-done race guard: NEVER overwrite `canceled` with `done`/`running`!
            if respect_canceled and str(existing["status"]) == "canceled" and status != "canceled":
                return self.get_job(job_id)
            sets: list[str] = ["updated_at = ?"]
            vals: list[Any] = [_utc_now()]
            if status is not None:
                sets.append("status = ?")
                vals.append(status)
            if progress is not None:
                sets.append("progress = ?")
                vals.append(max(0.0, min(100.0, float(progress))))
            if result is not None:
                sets.append("result_json = ?")
                vals.append(json.dumps(result, ensure_ascii=False, default=str))
            if error_message is not None:
                sets.append("error_message = ?")
                vals.append(error_message[:4000])
            if append_log:
                prev = str(existing["log_tail"] or "")
                merged = (prev + ("\n" if prev else "") + append_log.strip())[-8000:]
                sets.append("log_tail = ?")
                vals.append(merged)
            if output_dir is not None:
                sets.append("output_dir = ?")
                vals.append(output_dir)
            vals.append(job_id)
            where_clause = "WHERE job_id = ? AND status != 'canceled'" if (respect_canceled and status != "canceled") else "WHERE job_id = ?"
            conn.execute(f"UPDATE jobs SET {', '.join(sets)} {where_clause}", tuple(vals))
        return self.get_job(job_id)

    def cancel_job(self, job_id: str) -> JobRecord | None:
        with self._lock:
            ev = self._cancel_flags.get(job_id)
            if ev is not None:
                ev.set()
            rec = self.get_job(job_id)
            if rec is None:
                return None
            if rec.status in ("queued", "running"):
                return self.update_job(job_id, status="canceled", append_log="[canceled] Cancellation requested by user.")
            return rec

    def is_canceled(self, job_id: str) -> bool:
        ev = self._cancel_flags.get(job_id)
        if ev is not None and ev.is_set():
            return True
        rec = self.get_job(job_id)
        return rec is not None and rec.status == "canceled"

    def submit_async(
        self,
        *,
        job_type: str,
        engine_name: str,
        engine_version: str,
        backend_mode: str,
        params: dict[str, Any],
        output_dir: str | None,
        fn: Callable[[str, Callable[[float, str], None], Callable[[], bool]], dict[str, Any]],
    ) -> JobRecord:
        """Create a persistent job and execute `fn(job_id, report_progress, is_canceled)` in a worker thread."""
        rec = self.create_job(
            job_type=job_type,
            engine_name=engine_name,
            engine_version=engine_version,
            backend_mode=backend_mode,
            params=params,
            output_dir=output_dir,
            status="queued",
        )
        job_id = rec.job_id

        def _progress(pct: float, msg: str = "") -> None:
            self.update_job(job_id, progress=pct, append_log=msg or None)

        def _runner() -> None:
            try:
                if self.is_canceled(job_id):
                    return
                self.update_job(
                    job_id,
                    status="running",
                    progress=1.0,
                    append_log=f"[start] {job_type} via {engine_name}",
                    respect_canceled=True,
                )
                out = fn(job_id, _progress, lambda: self.is_canceled(job_id))
                if self.is_canceled(job_id):
                    self.update_job(job_id, status="canceled", append_log="[canceled] Stopped cleanly.")
                    return
                final_status: JobStatus = "exported_remote" if out.get("mode") == "remote_bundle" else "done"
                self.update_job(
                    job_id,
                    status=final_status,
                    progress=100.0,
                    result=out,
                    append_log=f"[complete] status={final_status}",
                    respect_canceled=True,
                )
            except InterruptedError:
                self.update_job(job_id, status="canceled", append_log="[canceled] Subprocess terminated cleanly.")
            except Exception as exc:
                tb = traceback.format_exc(limit=4)
                self.update_job(
                    job_id,
                    status="failed",
                    error_message=str(exc),
                    append_log=f"[error] {exc}\n{tb}",
                    respect_canceled=True,
                )
            finally:
                with self._lock:
                    self._cancel_flags.pop(job_id, None)

        self._executor.submit(_runner)
        return rec

    def shutdown(self) -> None:
        with self._lock:
            for ev in self._cancel_flags.values():
                ev.set()
        self._executor.shutdown(wait=True, cancel_futures=True)
        with self._lock:
            for conn in self._all_conns:
                try:
                    conn.close()
                except Exception:
                    pass
            self._all_conns.clear()
        self._local.conn = None
