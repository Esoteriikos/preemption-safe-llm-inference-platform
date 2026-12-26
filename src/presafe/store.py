"""Durable queue and checkpoint store: one SQLite file per job.

Every request is in exactly one of three states:

    pending  nobody is working on it
    leased   a worker owns it until ``lease_expires``; the lease can be renewed
    done     a result row exists

The checkpoint unit is one request. ``complete()`` changes the state to
``done`` and inserts the result row in the same transaction, so a crash at
any instruction boundary leaves the request either fully done or still
leased, never half-recorded.

Idempotency rule (lease expiry race): the first commit wins. ``complete()``
only succeeds if the caller still holds the current lease (same owner and
same lease generation). A worker whose lease expired and was taken by
another worker gets ``False`` back, drops its result, and the store records
a ``late_result_discarded`` event so the wasted work is counted. Reasons:
the first result may already have been exported; and with a deterministic
backend the two results are equal anyway.

Durability: WAL mode with ``synchronous=NORMAL``. A committed transaction
survives the process being killed at any point. It can be lost on power
failure or OS crash, which is outside this project's fault model (a
preempted VM has its disk detached, not corrupted, and the state file is
meant to live on network or persistent storage).
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .job import DEFAULT_GROUP_BY, Request, Result, group_key

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id            TEXT PRIMARY KEY,
    seq           INTEGER NOT NULL UNIQUE,
    prompt        TEXT NOT NULL,
    max_tokens    INTEGER NOT NULL,
    params        TEXT NOT NULL DEFAULT '{}',
    state         TEXT NOT NULL DEFAULT 'pending'
                  CHECK (state IN ('pending', 'leased', 'done')),
    lease_owner   TEXT,
    lease_gen     INTEGER NOT NULL DEFAULT 0,
    lease_expires REAL,
    lease_started REAL,
    attempts      INTEGER NOT NULL DEFAULT 0,
    done_at       REAL,
    group_key     TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS requests_state_seq ON requests (state, seq);
CREATE INDEX IF NOT EXISTS requests_owner ON requests (lease_owner);

CREATE TABLE IF NOT EXISTS results (
    id            TEXT PRIMARY KEY REFERENCES requests (id),
    text          TEXT NOT NULL,
    tokens        INTEGER NOT NULL,
    finish_reason TEXT NOT NULL,
    worker_id     TEXT NOT NULL,
    attempt       INTEGER NOT NULL,
    compute_s     REAL NOT NULL,
    finished_at   REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS workers (
    worker_id      TEXT PRIMARY KEY,
    pid            INTEGER,
    backend        TEXT,
    started_at     REAL NOT NULL,
    ready_at       REAL,
    last_seen      REAL,
    exited_at      REAL,
    exit_reason    TEXT,
    stop_requested INTEGER NOT NULL DEFAULT 0,
    pool           TEXT NOT NULL DEFAULT 'default',
    price          REAL
);

CREATE TABLE IF NOT EXISTS events (
    seq        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         REAL NOT NULL,
    kind       TEXT NOT NULL,
    worker_id  TEXT,
    request_id TEXT,
    detail     TEXT
);
CREATE INDEX IF NOT EXISTS events_kind ON events (kind);

CREATE TABLE IF NOT EXISTS runs (
    run_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at  REAL NOT NULL,
    finished_at REAL,
    params      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


@dataclass(frozen=True, slots=True)
class Lease:
    """A request owned by a worker. ``gen`` changes every time the request is leased."""

    request: Request
    seq: int
    gen: int
    attempt: int
    expires: float
    group: str = ""


@dataclass(frozen=True, slots=True)
class Counts:
    pending: int
    leased: int
    done: int
    expired: int  # leased rows whose lease has already expired (a subset of ``leased``)

    @property
    def total(self) -> int:
        return self.pending + self.leased + self.done

    @property
    def finished(self) -> bool:
        return self.total > 0 and self.done == self.total


class Store:
    """One connection to a job's state file. Not thread-safe: one Store per thread."""

    def __init__(self, path: Path | str, *, timeout: float = 60.0) -> None:
        self.path = Path(path)
        self._conn = sqlite3.connect(self.path, timeout=timeout, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute(f"PRAGMA busy_timeout={int(timeout * 1000)}")
        self._conn.executescript(SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(requests)")}
        if "group_key" not in cols:
            self._conn.execute("ALTER TABLE requests ADD COLUMN group_key TEXT NOT NULL DEFAULT ''")
        wcols = {r["name"] for r in self._conn.execute("PRAGMA table_info(workers)")}
        if "pool" not in wcols:
            self._conn.execute(
                "ALTER TABLE workers ADD COLUMN pool TEXT NOT NULL DEFAULT 'default'"
            )
        if "price" not in wcols:
            self._conn.execute("ALTER TABLE workers ADD COLUMN price REAL")
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS requests_group ON requests (group_key, state, seq)"
        )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        """BEGIN IMMEDIATE takes the write lock up front so two workers never interleave."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield self._conn
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        else:
            self._conn.execute("COMMIT")

    # ---- requests -----------------------------------------------------------------

    def load_requests(self, requests: list[Request], group_by: str = DEFAULT_GROUP_BY) -> int:
        """Insert requests in file order. A second call with the same ids is a no-op."""
        with self._tx() as c:
            c.executemany(
                "INSERT OR IGNORE INTO requests (id, seq, prompt, max_tokens, params, group_key)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (
                    (
                        r.id,
                        seq,
                        r.prompt,
                        r.max_tokens,
                        json.dumps(r.params, sort_keys=True),
                        group_key(r, group_by),
                    )
                    for seq, r in enumerate(requests)
                ),
            )
            return c.execute("SELECT COUNT(*) FROM requests").fetchone()[0]

    def group_counts(self, now: float | None = None) -> dict[str, int]:
        """Requests still to do (pending or expired lease) per group, largest first."""
        now = time.time() if now is None else now
        cur = self._conn.execute(
            "SELECT group_key, COUNT(*) AS n FROM requests"
            " WHERE state = 'pending' OR (state = 'leased' AND lease_expires < ?)"
            " GROUP BY group_key ORDER BY n DESC, MIN(seq)",
            (now,),
        )
        return {r["group_key"]: r["n"] for r in cur}

    def counts(self, now: float | None = None) -> Counts:
        now = time.time() if now is None else now
        row = self._conn.execute(
            "SELECT"
            " SUM(state = 'pending'), SUM(state = 'leased'), SUM(state = 'done'),"
            " SUM(state = 'leased' AND lease_expires < ?)"
            " FROM requests",
            (now,),
        ).fetchone()
        return Counts(*(int(v or 0) for v in row))

    AVAILABLE = "(state = 'pending' OR (state = 'leased' AND lease_expires < ?))"

    def _candidates(
        self, c: sqlite3.Connection, now: float, n: int, group: str | None, exclude: list[str]
    ) -> list[sqlite3.Row]:
        sql = f"SELECT id, state, lease_owner, group_key FROM requests WHERE {self.AVAILABLE}"
        args: list[Any] = [now]
        if group is not None:
            sql += " AND group_key = ?"
            args.append(group)
        if exclude:
            sql += f" AND id NOT IN ({','.join('?' * len(exclude))})"
            args.extend(exclude)
        sql += " ORDER BY seq LIMIT ?"
        args.append(n)
        return c.execute(sql, args).fetchall()

    def lease(
        self,
        worker_id: str,
        n: int,
        lease_s: float,
        now: float | None = None,
        prefer_group: str | None = None,
    ) -> list[Lease]:
        """Take up to ``n`` requests that are pending or whose lease has expired.

        Order of preference: the worker's ``prefer_group`` (the group it just
        worked on, so its prefix cache is warm), then the group with the most
        work left, then anything in file order. A batch therefore holds at most
        a few groups, and a group tends to stay on one worker.

        Reclaiming an expired lease bumps ``lease_gen`` so the previous owner's
        late ``complete()`` is rejected, and records a ``lease_reclaimed`` event.
        """
        now = time.time() if now is None else now
        if n < 1:
            return []
        with self._tx() as c:
            rows: list[sqlite3.Row] = []
            if prefer_group is not None:
                rows = self._candidates(c, now, n, prefer_group, [])
            if len(rows) < n:
                taken = [r["id"] for r in rows]
                best = c.execute(
                    f"SELECT group_key FROM requests WHERE {self.AVAILABLE}"
                    f" AND group_key != ? GROUP BY group_key"
                    f" ORDER BY COUNT(*) DESC, MIN(seq) LIMIT 1",
                    (now, "" if prefer_group is None else prefer_group),
                ).fetchone()
                if best is not None:
                    rows += self._candidates(c, now, n - len(rows), best["group_key"], taken)
            if len(rows) < n:
                taken = [r["id"] for r in rows]
                rows += self._candidates(c, now, n - len(rows), None, taken)
            if not rows:
                return []
            ids = [r["id"] for r in rows]
            marks = ",".join("?" * len(ids))
            c.execute(
                f"UPDATE requests SET state = 'leased', lease_owner = ?,"
                f" lease_gen = lease_gen + 1, lease_expires = ?, lease_started = ?,"
                f" attempts = attempts + 1 WHERE id IN ({marks})",
                (worker_id, now + lease_s, now, *ids),
            )
            c.executemany(
                "INSERT INTO events (ts, kind, worker_id, request_id, detail)"
                " VALUES (?, 'lease_reclaimed', ?, ?, ?)",
                (
                    (now, worker_id, r["id"], r["lease_owner"])
                    for r in rows
                    if r["state"] == "leased"
                ),
            )
            full = c.execute(
                f"SELECT id, seq, prompt, max_tokens, params, lease_gen, attempts, lease_expires,"
                f" group_key FROM requests WHERE id IN ({marks}) ORDER BY group_key, seq",
                ids,
            ).fetchall()
        return [
            Lease(
                request=Request(
                    id=r["id"],
                    prompt=r["prompt"],
                    max_tokens=r["max_tokens"],
                    params=json.loads(r["params"]),
                ),
                seq=r["seq"],
                gen=r["lease_gen"],
                attempt=r["attempts"],
                expires=r["lease_expires"],
                group=r["group_key"],
            )
            for r in full
        ]

    def renew(
        self, worker_id: str, leases: list[Lease], lease_s: float, now: float | None = None
    ) -> set[str]:
        """Extend the leases this worker still owns. Returns the ids that were extended."""
        now = time.time() if now is None else now
        if not leases:
            return set()
        renewed: set[str] = set()
        with self._tx() as c:
            for lease in leases:
                cur = c.execute(
                    "UPDATE requests SET lease_expires = ? WHERE id = ? AND state = 'leased'"
                    " AND lease_owner = ? AND lease_gen = ?",
                    (now + lease_s, lease.request.id, worker_id, lease.gen),
                )
                if cur.rowcount:
                    renewed.add(lease.request.id)
        return renewed

    def complete(
        self, worker_id: str, lease: Lease, result: Result, now: float | None = None
    ) -> bool:
        """Record a result and mark the request done, atomically.

        Returns False (and records ``late_result_discarded``) when the caller no
        longer holds the lease: it expired and another worker took it, or the
        request was already completed.
        """
        now = time.time() if now is None else now
        with self._tx() as c:
            cur = c.execute(
                "UPDATE requests SET state = 'done', lease_owner = NULL, lease_expires = NULL,"
                " done_at = ? WHERE id = ? AND state = 'leased' AND lease_owner = ?"
                " AND lease_gen = ?",
                (now, lease.request.id, worker_id, lease.gen),
            )
            if cur.rowcount != 1:
                c.execute(
                    "INSERT INTO events (ts, kind, worker_id, request_id, detail)"
                    " VALUES (?, 'late_result_discarded', ?, ?, ?)",
                    (now, worker_id, lease.request.id, json.dumps({"compute_s": result.compute_s})),
                )
                return False
            self._insert_result(c, lease, result, worker_id, now)
            return True

    @staticmethod
    def _insert_result(
        c: sqlite3.Connection, lease: Lease, result: Result, worker_id: str, now: float
    ) -> None:
        c.execute(
            "INSERT INTO results (id, text, tokens, finish_reason, worker_id, attempt,"
            " compute_s, finished_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                lease.request.id,
                result.text,
                result.tokens,
                result.finish_reason,
                worker_id,
                lease.attempt,
                result.compute_s,
                now,
            ),
        )

    def release(self, worker_id: str, leases: list[Lease], now: float | None = None) -> int:
        """Give unfinished leases back immediately (clean shutdown). Returns how many."""
        now = time.time() if now is None else now
        if not leases:
            return 0
        with self._tx() as c:
            total = 0
            for lease in leases:
                cur = c.execute(
                    "UPDATE requests SET state = 'pending', lease_owner = NULL,"
                    " lease_expires = NULL WHERE id = ? AND state = 'leased'"
                    " AND lease_owner = ? AND lease_gen = ?",
                    (lease.request.id, worker_id, lease.gen),
                )
                if cur.rowcount:
                    total += 1
                    c.execute(
                        "INSERT INTO events (ts, kind, worker_id, request_id)"
                        " VALUES (?, 'lease_released', ?, ?)",
                        (now, worker_id, lease.request.id),
                    )
            return total

    def results(self) -> Iterator[Result]:
        """Accepted results in request file order."""
        cur = self._conn.execute(
            "SELECT r.id, r.text, r.tokens, r.finish_reason, r.worker_id, r.attempt, r.compute_s"
            " FROM results r JOIN requests q ON q.id = r.id ORDER BY q.seq"
        )
        for row in cur:
            yield Result(
                id=row["id"],
                text=row["text"],
                tokens=row["tokens"],
                finish_reason=row["finish_reason"],
                worker_id=row["worker_id"],
                attempt=row["attempt"],
                compute_s=row["compute_s"],
            )

    def result_count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM results").fetchone()[0]

    # ---- workers ------------------------------------------------------------------

    def worker_started(
        self,
        worker_id: str,
        pid: int,
        backend: str,
        now: float | None = None,
        pool: str = "default",
        price: float | None = None,
    ) -> None:
        """Register a worker. The coordinator calls this at spawn time and the worker again
        once its interpreter is up; the earlier start wins so startup time is billed."""
        now = time.time() if now is None else now
        with self._tx() as c:
            c.execute(
                "INSERT INTO workers (worker_id, pid, backend, started_at, last_seen, pool, price)"
                " VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT (worker_id) DO UPDATE SET"
                " pid = excluded.pid, backend = excluded.backend, last_seen = excluded.last_seen,"
                " started_at = MIN(started_at, excluded.started_at),"
                " pool = excluded.pool, price = COALESCE(excluded.price, price)",
                (worker_id, pid, backend, now, now, pool, price),
            )

    def worker_ready(self, worker_id: str, now: float | None = None) -> None:
        now = time.time() if now is None else now
        with self._tx() as c:
            c.execute(
                "UPDATE workers SET ready_at = ?, last_seen = ? WHERE worker_id = ?",
                (now, now, worker_id),
            )

    def heartbeat(self, worker_id: str, now: float | None = None) -> bool:
        """Update last_seen; returns True if a stop has been requested for this worker."""
        now = time.time() if now is None else now
        with self._tx() as c:
            c.execute("UPDATE workers SET last_seen = ? WHERE worker_id = ?", (now, worker_id))
            row = c.execute(
                "SELECT stop_requested FROM workers WHERE worker_id = ?", (worker_id,)
            ).fetchone()
        return bool(row and row[0])

    def request_stop(self, worker_id: str) -> None:
        with self._tx() as c:
            c.execute("UPDATE workers SET stop_requested = 1 WHERE worker_id = ?", (worker_id,))

    def worker_exited(self, worker_id: str, reason: str, now: float | None = None) -> None:
        """Record the exit. The first writer wins; a coordinator and the worker may both call it."""
        now = time.time() if now is None else now
        with self._tx() as c:
            c.execute(
                "UPDATE workers SET exited_at = COALESCE(exited_at, ?),"
                " exit_reason = COALESCE(exit_reason, ?) WHERE worker_id = ?",
                (now, reason, worker_id),
            )

    def workers(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._conn.execute("SELECT * FROM workers ORDER BY started_at")]

    def pool_stats(self, now: float | None = None) -> dict[str, dict[str, Any]]:
        """Per pool: workers, alive, billed seconds, accepted results and their compute."""
        now = time.time() if now is None else now
        out: dict[str, dict[str, Any]] = {}
        for w in self._conn.execute(
            "SELECT pool, COUNT(*) AS n, SUM(exited_at IS NULL) AS alive,"
            " SUM(COALESCE(exited_at, ?) - started_at) AS billed,"
            " AVG(COALESCE(ready_at, exited_at, ?) - started_at) AS startup,"
            " AVG(ready_at - started_at) AS startup_ready, SUM(ready_at IS NOT NULL) AS ready"
            " FROM workers GROUP BY pool",
            (now, now),
        ):
            out[w["pool"]] = {
                "workers": w["n"],
                "alive": int(w["alive"] or 0),
                "billed_s": float(w["billed"] or 0.0),
                "startup_s": float(w["startup"] or 0.0),
                "startup_ready_s": None
                if w["startup_ready"] is None
                else float(w["startup_ready"]),
                "ready": int(w["ready"] or 0),
                "done": 0,
                "useful_s": 0.0,
            }
        for r in self._conn.execute(
            "SELECT w.pool, COUNT(*) AS n, SUM(r.compute_s) AS c FROM results r"
            " JOIN workers w ON w.worker_id = r.worker_id GROUP BY w.pool"
        ):
            out.setdefault(
                r["pool"],
                {
                    "workers": 0,
                    "alive": 0,
                    "billed_s": 0.0,
                    "startup_s": 0.0,
                    "startup_ready_s": None,
                    "ready": 0,
                    "done": 0,
                    "useful_s": 0.0,
                },
            )
            out[r["pool"]]["done"] = r["n"]
            out[r["pool"]]["useful_s"] = float(r["c"] or 0.0)
        return out

    # ---- events, runs, meta -------------------------------------------------------

    def add_event(
        self,
        kind: str,
        worker_id: str | None = None,
        request_id: str | None = None,
        detail: Any = None,
        now: float | None = None,
    ) -> None:
        now = time.time() if now is None else now
        with self._tx() as c:
            c.execute(
                "INSERT INTO events (ts, kind, worker_id, request_id, detail)"
                " VALUES (?, ?, ?, ?, ?)",
                (now, kind, worker_id, request_id, None if detail is None else json.dumps(detail)),
            )

    def event_counts(self) -> dict[str, int]:
        return {
            r["kind"]: r["n"]
            for r in self._conn.execute("SELECT kind, COUNT(*) AS n FROM events GROUP BY kind")
        }

    def events(self, kind: str | None = None) -> list[dict[str, Any]]:
        if kind is None:
            cur = self._conn.execute("SELECT * FROM events ORDER BY seq")
        else:
            cur = self._conn.execute("SELECT * FROM events WHERE kind = ? ORDER BY seq", (kind,))
        return [dict(r) for r in cur]

    def start_run(self, params: dict[str, Any], now: float | None = None) -> int:
        now = time.time() if now is None else now
        with self._tx() as c:
            cur = c.execute(
                "INSERT INTO runs (started_at, params) VALUES (?, ?)",
                (now, json.dumps(params, sort_keys=True, default=str)),
            )
            if self.get_meta("first_run_at") is None:
                c.execute(
                    "INSERT INTO meta (key, value) VALUES ('first_run_at', ?)", (json.dumps(now),)
                )
            return int(cur.lastrowid or 0)

    def finish_run(self, run_id: int, now: float | None = None) -> None:
        now = time.time() if now is None else now
        with self._tx() as c:
            c.execute("UPDATE runs SET finished_at = ? WHERE run_id = ?", (now, run_id))
            if self.counts(now).finished and self.get_meta("finished_at") is None:
                c.execute(
                    "INSERT INTO meta (key, value) VALUES ('finished_at', ?)", (json.dumps(now),)
                )

    def runs(self) -> list[dict[str, Any]]:
        out = []
        for r in self._conn.execute("SELECT * FROM runs ORDER BY run_id"):
            d = dict(r)
            d["params"] = json.loads(d["params"])
            out.append(d)
        return out

    def get_meta(self, key: str) -> Any:
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return None if row is None else json.loads(row[0])

    def set_meta(self, key: str, value: Any) -> None:
        with self._tx() as c:
            c.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, json.dumps(value))
            )

    # ---- aggregate views used by status -------------------------------------------

    def result_stats(self) -> dict[str, Any]:
        row = self._conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(tokens), 0), COALESCE(SUM(compute_s), 0.0),"
            " MIN(finished_at), MAX(finished_at), COALESCE(SUM(attempt > 1), 0) FROM results"
        ).fetchone()
        return {
            "count": row[0],
            "tokens": row[1],
            "compute_s": row[2],
            "first_at": row[3],
            "last_at": row[4],
            "retried": row[5],
        }

    def done_since(self, since: float) -> int:
        return self._conn.execute(
            "SELECT COUNT(*) FROM results WHERE finished_at >= ?", (since,)
        ).fetchone()[0]

    def discarded_compute_s(self) -> float:
        total = 0.0
        for r in self._conn.execute(
            "SELECT detail FROM events WHERE kind = 'late_result_discarded' AND detail IS NOT NULL"
        ):
            total += float(json.loads(r[0]).get("compute_s", 0.0))
        return total
