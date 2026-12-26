"""A finished job written straight into the store with fixed timestamps.

The dashboard tests open this instead of running workers, so what they see
does not depend on how fast the machine is: the worker count, the kills, the
reclaimed leases and the one late result are the same everywhere.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from presafe.cli import submit
from presafe.job import JobDir, Result
from presafe.store import Store

BACKEND = "tests.double:StepBackend"
T0 = 1_700_000_000.0
BATCH = 16
BATCH_S = 2.0  # one batch of 16 takes this long on a ready worker
LEASE_S = 5.0
STARTUP_S = 2.0

# worker id -> when it starts, relative to T0; None in "killed" means it runs to the end
PLAN: dict[str, dict[str, Any]] = {
    "w-first": {"start": 0.0, "killed": (20.0, "hard")},
    "w-second": {"start": 0.0, "killed": (38.0, "soft")},
    "w-third": {"start": 20.5, "killed": None},
    "w-fourth": {"start": 38.5, "killed": None},
}


def write_requests(path: Path, n: int, prefix: str = "r") -> None:
    with path.open("w", encoding="utf-8") as fh:
        for i in range(n):
            prompt = f'ask {i} <script>alert({i})</script> & "quotes"'
            fh.write(json.dumps({"id": f"{prefix}{i}", "prompt": prompt, "max_tokens": 48}) + "\n")


def record_job(
    root: Path,
    name: str = "recorded",
    *,
    owner: str = "ann",
    weight: float = 2.0,
    budget_usd: float | None = 5.0,
    n: int = 720,
    deadline_s: float | None = 120.0,
    price: float = 2.0,
) -> dict[str, Any]:
    """Write the job and return the facts a test can assert against."""
    reqs = root / f"{name}.jsonl"
    write_requests(reqs, n)
    job = root / name
    submit(reqs, job, name=name, owner=owner, weight=weight, budget_usd=budget_usd)
    facts: dict[str, Any] = {
        "job": job,
        "workers": list(PLAN),
        "kills_hard": 1,
        "kills_soft": 1,
        "rejected": 1,
    }
    with Store(JobDir(job).state_file) as store:
        run_id = store.start_run({"deadline_s": deadline_s, "workers": 2}, now=T0)
        alive: dict[str, float] = {}  # worker -> ready_at (absolute)
        pending_kill: dict[str, tuple[float, str]] = {}
        started: set[str] = set()
        stale: list[tuple[str, Any]] = []  # leases of the hard-killed worker
        late_sent = False
        t = 0.0
        while t < 10_000:
            now = T0 + t
            for w, p in PLAN.items():
                if w not in started and p["start"] <= t:
                    store.worker_started(w, 4000 + len(started), BACKEND, now=now, price=price)
                    store.worker_ready(w, now=now + STARTUP_S)
                    alive[w] = now + STARTUP_S
                    started.add(w)
                    if p["killed"]:
                        pending_kill[w] = p["killed"]
            if store.counts(now).finished:
                break
            for w, ready_at in list(alive.items()):
                if ready_at > now:
                    continue
                kill = pending_kill.get(w)
                if kill and kill[0] <= t:
                    leases = store.lease(w, BATCH, LEASE_S, now=now)
                    if kill[1] == "hard":
                        store.add_event("kill_hard", worker_id=w, now=now + 0.3)
                        store.worker_exited(w, "hard_kill", now=now + 0.3)
                        stale = [(w, lease) for lease in leases]
                    else:
                        store.add_event("kill_soft", worker_id=w, now=now + 0.2)
                        store.release(w, leases, now=now + 0.4)
                        store.worker_exited(w, "soft_kill", now=now + 0.5)
                    del alive[w]
                    del pending_kill[w]
                    continue
                leases = store.lease(w, BATCH, LEASE_S, now=now)
                for i, lease in enumerate(leases):
                    tokens = 4 + (lease.seq * 7) % 44
                    done_at = now + BATCH_S * (i + 1) / (len(leases) + 1)
                    r = Result(
                        id=lease.request.id,
                        text="x " * tokens,
                        tokens=tokens,
                        finish_reason="length" if tokens == 48 else "eos",
                        worker_id=w,
                        attempt=lease.attempt,
                        compute_s=tokens * 0.02,
                    )
                    assert store.complete(w, lease, r, now=done_at)
            if stale and not late_sent and t >= 30.0:
                # the hard-killed worker's result for a lease someone else reclaimed
                w, lease = stale[0]
                r = Result(id=lease.request.id, text="late", tokens=3, finish_reason="eos")
                assert not store.complete(w, lease, r, now=now)
                late_sent = True
            t += BATCH_S
        end = T0 + t
        for w in alive:
            store.worker_exited(w, "finished", now=end)
        store.finish_run(run_id, now=end)
        facts["end"] = end
        facts["done"] = store.counts(end).done
    return facts
