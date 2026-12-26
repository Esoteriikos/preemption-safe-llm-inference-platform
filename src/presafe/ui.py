"""The dashboard: one page that answers how a job is doing, live or from a finished job.

``presafe ui --job DIR [--job DIR ...]`` serves it on 127.0.0.1 with a JSON
endpoint the page polls; ``presafe status --html FILE`` writes the same page
with the data inlined, so a finished job opens from a file. The page is
plain HTML, CSS and JavaScript in ``static/ui.html``; nothing is fetched
from outside, and every string from the job (ids, prompts, worker ids) is
escaped by the page before it is shown.
"""

from __future__ import annotations

import json
import math
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from .job import JobDir
from .status import compute_status
from .store import Store

MAX_EMBEDDED_REQUESTS = 20_000
BUCKETS = 120
TEST_ENGINE_PREFIX = "tests."


def _page_template() -> str:
    return resources.files("presafe").joinpath("static/ui.html").read_text(encoding="utf-8")


def _series(store: Store, workers: list[dict[str, Any]], t0: float, t1: float) -> dict[str, Any]:
    if not workers:
        return {"buckets": [], "width_s": 1.0, "results_per_s": [], "alive": [], "reclaimed": []}
    span = max(1e-6, t1 - t0)
    n = min(BUCKETS, max(1, int(math.ceil(span))))
    width = span / n
    results = [0] * n
    reclaimed = [0] * n
    for (ts,) in store._conn.execute("SELECT finished_at FROM results"):
        i = min(n - 1, int((ts - t0) / width))
        if i >= 0:
            results[i] += 1
    for (ts,) in store._conn.execute("SELECT ts FROM events WHERE kind = 'lease_reclaimed'"):
        i = min(n - 1, max(0, int((ts - t0) / width)))
        reclaimed[i] += 1
    alive = []
    for i in range(n):
        mid = t0 + (i + 0.5) * width
        alive.append(
            sum(
                1
                for w in workers
                if w["started_at"] <= mid and (w["exited_at"] is None or w["exited_at"] > mid)
            )
        )
    return {
        "buckets": [i * width for i in range(n)],
        "width_s": width,
        "results_per_s": [r / width for r in results],
        "alive": alive,
        "reclaimed": reclaimed,
    }


def _requests(store: Store, q: str, state: str, sort: str, limit: int, t0: float) -> dict[str, Any]:
    where = []
    args: list[Any] = []
    if state in ("pending", "leased", "done"):
        where.append("r.state = ?")
        args.append(state)
    if q:
        where.append("(r.id LIKE ? OR r.prompt LIKE ?)")
        like = f"%{q}%"
        args += [like, like]
    sql_where = (" WHERE " + " AND ".join(where)) if where else ""
    order = {
        "attempts": "r.attempts DESC, r.seq",
        "done_at": "r.done_at DESC, r.seq",
        "tokens": "res.tokens DESC, r.seq",
    }.get(sort, "r.seq")
    total = store._conn.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
    matching = store._conn.execute(f"SELECT COUNT(*) FROM requests r{sql_where}", args).fetchone()[
        0
    ]
    rows = store._conn.execute(
        "SELECT r.seq, r.id, r.state, r.attempts, r.lease_owner, r.done_at, r.prompt,"
        " res.worker_id, res.tokens, res.finish_reason"
        f" FROM requests r LEFT JOIN results res ON res.id = r.id{sql_where}"
        f" ORDER BY {order} LIMIT ?",
        [*args, limit],
    ).fetchall()
    return {
        "total": total,
        "matching": matching,
        "embedded": len(rows),
        "truncated": len(rows) < matching and limit >= MAX_EMBEDDED_REQUESTS,
        "rows": [
            {
                "seq": r["seq"],
                "id": r["id"],
                "state": r["state"],
                "attempts": r["attempts"],
                "lease_owner": r["lease_owner"],
                "done_at": r["done_at"],
                "prompt": r["prompt"][:400],
                "worker": r["worker_id"],
                "tokens": r["tokens"],
                "finish_reason": r["finish_reason"],
            }
            for r in rows
        ],
    }


def _deadline(store: Store, finished_at: float | None, now: float) -> dict[str, Any] | None:
    runs = store.runs()
    run = next((r for r in reversed(runs) if r["params"].get("deadline_s")), None)
    if run is None:
        return None
    deadline_s = float(run["params"]["deadline_s"])
    end = finished_at if finished_at is not None else now
    left = deadline_s - (end - run["started_at"])
    plans = store.events("replan")
    last = None
    if plans:
        d = json.loads(plans[-1]["detail"] or "{}")
        last = ", ".join(f"{k} {v}" for k, v in (d.get("counts") or {}).items())
    return {
        "deadline_s": deadline_s,
        "left_s": left,
        "met": left >= 0,
        "plans": len(plans),
        "last_plan": last,
    }


def job_snapshot(
    job: JobDir,
    price: float,
    now: float | None = None,
    *,
    q: str = "",
    state: str = "",
    sort: str = "seq",
    limit: int = 200,
) -> dict[str, Any]:
    """Everything the page shows for one job, as plain data."""
    now = time.time() if now is None else now
    meta = job.read_meta()
    with Store(job.state_file) as store:
        st = compute_status(store, price, now=now)
        workers = store.workers()
        stats = store.result_stats()
        per_worker = dict(
            store._conn.execute("SELECT worker_id, COUNT(*) FROM results GROUP BY worker_id")
        )
        starts = [w["started_at"] for w in workers]
        t0 = min(starts) if starts else now
        ends = [w["exited_at"] if w["exited_at"] is not None else now for w in workers]
        t1 = max(ends) if ends else now
        if stats["last_at"]:
            t1 = max(t1, stats["last_at"])
        kills = [
            {"t": e["ts"], "worker": e["worker_id"], "hard": e["kind"] == "kill_hard"}
            for e in store.events()
            if e["kind"] in ("kill_soft", "kill_hard")
        ]
        killed = {k["worker"]: ("hard" if k["hard"] else "soft") for k in kills}
        exhausted = store.event_counts().get("budget_exhausted", 0) > 0 and not st.finished
        engine = workers[0]["backend"] if workers else "none"
        snap = {
            "name": meta["name"],
            "job": str(job.root),
            "owner": meta.get("owner", ""),
            "weight": float(meta.get("weight", 1.0)),
            "budget_usd": meta.get("budget_usd"),
            "budget_exhausted": exhausted,
            "engine": engine,
            "test_engine": engine.startswith(TEST_ENGINE_PREFIX),
            "status": st.to_dict(),
            "results": stats["count"],
            "finished_at": stats["last_at"] if st.finished else None,
            "t0": t0,
            "t1": t1,
            "workers": [
                {
                    "id": w["worker_id"],
                    "pool": w["pool"],
                    "price": w["price"],
                    "pid": w["pid"],
                    "started": w["started_at"],
                    "ready": w["ready_at"],
                    "exited": w["exited_at"],
                    "exit_reason": w["exit_reason"],
                    "killed": killed.get(w["worker_id"]),
                    "results": per_worker.get(w["worker_id"], 0),
                }
                for w in workers
            ],
            "kills": kills,
            "deadline": _deadline(store, stats["last_at"] if st.finished else None, now),
            "series": _series(store, workers, t0, t1),
            "requests": _requests(store, q, state, sort, limit, t0),
        }
    return snap


def state_payload(
    jobs: list[JobDir],
    price: float,
    *,
    selected: int = 0,
    q: str = "",
    state: str = "",
    sort: str = "seq",
    limit: int = 200,
    now: float | None = None,
) -> dict[str, Any]:
    """All jobs' summaries; the selected one carries the request list for the filters."""
    now = time.time() if now is None else now
    out = []
    for i, job in enumerate(jobs):
        if i == selected:
            out.append(job_snapshot(job, price, now, q=q, state=state, sort=sort, limit=limit))
        else:
            out.append(job_snapshot(job, price, now, limit=0))
    # worker time while every job still had work: the window in which the shares
    # can be compared with the weights
    ends = [j["finished_at"] for j in out if j["finished_at"] is not None]
    until = min(ends) if len(ends) == len(out) else (min(ends + [now]) if ends else now)
    t0 = min(j["t0"] for j in out)
    for j in out:
        j["billed_shared_s"] = sum(
            max(0.0, min(w["exited"] if w["exited"] is not None else now, until) - w["started"])
            for w in j["workers"]
        )
    return {"now": now, "jobs": out, "selected": selected, "shared_until_s": until - t0}


def render_page(payload: dict[str, Any] | None) -> str:
    """The page. With a payload the data is inlined (a snapshot); without, it polls the API."""
    tpl = _page_template()
    if payload is None:
        return tpl
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    return tpl.replace("/*__PRESAFE_DATA__*/null", data, 1)


def write_snapshot(jobs: list[JobDir], out: Path, price: float) -> dict[str, Any]:
    payload = state_payload(jobs, price, limit=MAX_EMBEDDED_REQUESTS)
    out.write_text(render_page(payload), encoding="utf-8")
    return payload


class _Handler(BaseHTTPRequestHandler):
    jobs: list[JobDir] = []
    price: float = 2.0
    quiet = True

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: D401
        if not self.quiet:
            super().log_message(fmt, *args)

    def _send(self, code: HTTPStatus, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        url = urlsplit(self.path)
        if url.path in ("/", "/index.html"):
            self._send(HTTPStatus.OK, render_page(None).encode("utf-8"), "text/html; charset=utf-8")
            return
        if url.path == "/api/state":
            qs = parse_qs(url.query)

            def one(key: str, default: str = "") -> str:
                return qs.get(key, [default])[0]

            try:
                selected = max(0, min(len(self.jobs) - 1, int(one("job", "0") or 0)))
                limit = max(1, min(MAX_EMBEDDED_REQUESTS, int(one("limit", "200") or 200)))
                payload = state_payload(
                    self.jobs,
                    self.price,
                    selected=selected,
                    q=one("q")[:200],
                    state=one("state"),
                    sort=one("sort", "seq"),
                    limit=limit,
                )
            except Exception as exc:  # the page shows the error and keeps polling
                body = json.dumps({"error": repr(exc)}).encode("utf-8")
                self._send(HTTPStatus.INTERNAL_SERVER_ERROR, body, "application/json")
                return
            self._send(HTTPStatus.OK, json.dumps(payload).encode("utf-8"), "application/json")
            return
        self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain; charset=utf-8")


class UiServer:
    """The dashboard server; ``start`` returns once it listens."""

    def __init__(
        self, jobs: list[JobDir], price: float, host: str = "127.0.0.1", port: int = 8765
    ) -> None:
        handler = type("Handler", (_Handler,), {"jobs": jobs, "price": price})
        self.httpd = ThreadingHTTPServer((host, port), handler)
        self.httpd.daemon_threads = True
        self.thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        host, port = self.httpd.server_address[:2]
        return f"http://{host}:{port}/"

    def start(self) -> None:
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def serve(jobs: list[JobDir], price: float, host: str, port: int, open_browser: bool) -> int:
    server = UiServer(jobs, price, host, port)
    print(f"presafe ui: {server.url}  (Ctrl-C stops it)", file=sys.stderr, flush=True)
    if open_browser:
        webbrowser.open(server.url)
    try:
        server.httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.httpd.server_close()
    return 0


def screenshot(jobs: list[JobDir], out: Path, price: float, width: int = 1280) -> Path:
    """Render the snapshot page in a headless browser (needs the ``browser`` group)."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise SystemExit(
            "screenshots need Playwright: uv sync --group browser && uv run playwright install"
            " chromium"
        ) from exc
    html_path = out.with_suffix(".html")
    write_snapshot(jobs, html_path, price)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": width, "height": 900})
        page.goto(html_path.resolve().as_uri())
        page.wait_for_selector("#requests table")
        page.screenshot(path=str(out), full_page=True)
        browser.close()
    html_path.unlink()
    return out
