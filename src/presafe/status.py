"""Progress, wasted work and cost, computed from the state file.

Definitions used everywhere in this project:

* billed seconds: the sum of every worker's lifetime, from process start to
  exit (or now). This is what a GPU-hour price is charged on.
* useful seconds: the sum of ``compute_s`` over accepted results, the share
  of backend time that produced a result which is in the output.
* wasted seconds: billed minus useful. It includes model load time, work
  lost to kills mid-batch, results rejected after a lease was lost, and
  idle polling at the tail of a job. Startup and rejected work are also
  reported on their own so the rest can be read as "lost in flight and idle".
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

from .store import Store

RECENT_WINDOW_S = 10.0


@dataclass(slots=True)
class Status:
    total: int
    done: int
    pending: int
    leased: int
    expired_leases: int
    finished: bool
    elapsed_s: float
    throughput_rps: float
    recent_rps: float
    tokens: int
    tokens_per_s: float
    eta_s: float | None
    workers_total: int
    workers_alive: int
    billed_s: float
    useful_s: float
    startup_s: float
    rejected_s: float
    wasted_s: float
    wasted_fraction: float
    price_per_gpu_hour: float
    cost: float
    cost_estimate_total: float | None
    retried_results: int
    leases_reclaimed: int
    leases_released: int
    results_rejected: int
    kills_soft: int
    kills_hard: int
    worker_restarts: int
    pools: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_status(store: Store, price_per_gpu_hour: float, now: float | None = None) -> Status:
    now = time.time() if now is None else now
    counts = store.counts(now)
    stats = store.result_stats()
    events = store.event_counts()
    workers = store.workers()

    start = store.get_meta("first_run_at")
    finished_at = store.get_meta("finished_at")
    end = finished_at if finished_at is not None else now
    elapsed = max(0.0, (end - start)) if start is not None else 0.0

    billed = 0.0
    startup = 0.0
    alive = 0
    cost = 0.0
    pool_cost: dict[str, float] = {}
    for w in workers:
        exited = w["exited_at"]
        stop = exited if exited is not None else now
        life = max(0.0, stop - w["started_at"])
        billed += life
        price = w.get("price")
        worker_cost = life / 3600.0 * (price if price is not None else price_per_gpu_hour)
        cost += worker_cost
        pool_cost[w.get("pool") or "default"] = (
            pool_cost.get(w.get("pool") or "default", 0.0) + worker_cost
        )
        ready = w["ready_at"]
        startup += max(0.0, (ready if ready is not None else stop) - w["started_at"])
        if exited is None:
            alive += 1
    pools = store.pool_stats(now)
    for name, st in pools.items():
        st["cost"] = pool_cost.get(name, 0.0)
        st["rate"] = st["done"] / st["billed_s"] if st["billed_s"] > 0 else 0.0
        st["wasted_fraction"] = (
            max(0.0, st["billed_s"] - st["useful_s"]) / st["billed_s"]
            if st["billed_s"] > 0
            else 0.0
        )

    useful = float(stats["compute_s"])
    rejected_s = store.discarded_compute_s()
    wasted = max(0.0, billed - useful)
    throughput = counts.done / elapsed if elapsed > 0 else 0.0
    recent = (
        store.done_since(now - RECENT_WINDOW_S) / RECENT_WINDOW_S if not counts.finished else 0.0
    )
    remaining = counts.total - counts.done
    rate_for_eta = recent if recent > 0 else throughput
    eta = None if counts.finished else (remaining / rate_for_eta if rate_for_eta > 0 else None)
    est_total = None
    if counts.finished:
        est_total = cost
    elif eta is not None:
        hourly = sum(
            (w.get("price") if w.get("price") is not None else price_per_gpu_hour)
            for w in workers
            if w["exited_at"] is None
        )
        est_total = cost + eta * (hourly if hourly > 0 else price_per_gpu_hour) / 3600.0

    return Status(
        total=counts.total,
        done=counts.done,
        pending=counts.pending,
        leased=counts.leased,
        expired_leases=counts.expired,
        finished=counts.finished,
        elapsed_s=elapsed,
        throughput_rps=throughput,
        recent_rps=recent,
        tokens=int(stats["tokens"]),
        tokens_per_s=stats["tokens"] / elapsed if elapsed > 0 else 0.0,
        eta_s=eta,
        workers_total=len(workers),
        workers_alive=alive,
        billed_s=billed,
        useful_s=useful,
        startup_s=startup,
        rejected_s=rejected_s,
        wasted_s=wasted,
        wasted_fraction=(wasted / billed) if billed > 0 else 0.0,
        price_per_gpu_hour=price_per_gpu_hour,
        cost=cost,
        cost_estimate_total=est_total,
        retried_results=int(stats["retried"]),
        leases_reclaimed=events.get("lease_reclaimed", 0),
        leases_released=events.get("lease_released", 0),
        results_rejected=events.get("late_result_discarded", 0),
        kills_soft=events.get("kill_soft", 0),
        kills_hard=events.get("kill_hard", 0),
        worker_restarts=events.get("worker_restart", 0),
        pools=pools,
    )


def _fmt_s(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    if seconds < 90:
        return f"{seconds:.1f}s"
    m, s = divmod(int(seconds), 60)
    if m < 90:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m"


def format_status(st: Status, name: str = "", meta: dict[str, Any] | None = None) -> str:
    pct = 100.0 * st.done / st.total if st.total else 0.0
    bar_w = 30
    filled = int(bar_w * st.done / st.total) if st.total else 0
    bar = "#" * filled + "." * (bar_w - filled)
    state = "finished" if st.finished else ("running" if st.workers_alive else "stopped")
    lines = [
        f"job {name} [{bar}] {pct:5.1f}%  {state}",
        f"  requests   done {st.done:>7}  pending {st.pending:>7}  leased {st.leased:>5}"
        f"  (expired {st.expired_leases})  of {st.total}",
        f"  time       elapsed {_fmt_s(st.elapsed_s):>8}  eta {_fmt_s(st.eta_s):>8}"
        f"  throughput {st.throughput_rps:.1f} req/s overall, {st.recent_rps:.1f} req/s recent,"
        f" {st.tokens_per_s:.0f} tok/s",
        f"  workers    alive {st.workers_alive}  total {st.workers_total}"
        f"  kills soft {st.kills_soft} hard {st.kills_hard}  restarts {st.worker_restarts}",
        f"  gpu time   billed {_fmt_s(st.billed_s):>8}  useful {_fmt_s(st.useful_s):>8}"
        f"  wasted {_fmt_s(st.wasted_s):>8} ({100 * st.wasted_fraction:.1f}%)"
        f"  of which startup {_fmt_s(st.startup_s)}, rejected results {_fmt_s(st.rejected_s)}",
        f"  recovery   leases reclaimed {st.leases_reclaimed}  released {st.leases_released}"
        f"  results rejected {st.results_rejected}  retried {st.retried_results}",
        f"  cost       ${st.cost:.4f} so far"
        + (
            f"  (estimated total ${st.cost_estimate_total:.4f})"
            if st.cost_estimate_total is not None and not st.finished
            else ""
        ),
    ]
    if meta and (meta.get("owner") or meta.get("budget_usd") is not None):
        budget = meta.get("budget_usd")
        lines.append(
            f"  owner      {meta.get('owner') or '-'}  weight {meta.get('weight', 1.0):g}"
            + (
                f"  budget ${budget:.2f} ({100 * st.cost / budget:.0f}% spent)"
                if budget
                else ("  budget $0.00" if budget is not None else "")
            )
        )
    if st.pools and (len(st.pools) > 1 or "default" not in st.pools):
        for name, p in st.pools.items():
            lines.append(
                f"  pool {name:<10} workers {p['workers']:>3} alive {p['alive']:>2}"
                f"  billed {_fmt_s(p['billed_s']):>8}  done {p['done']:>7}"
                f"  {p['rate']:.2f} req/s per worker  wasted {100 * p['wasted_fraction']:.0f}%"
                f"  ${p['cost']:.4f}"
            )
    return "\n".join(lines)
