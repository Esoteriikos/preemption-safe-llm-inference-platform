"""Load and failure tests: many writers on one state file, many worker processes, a worker
that crashes, one that hangs, and a coordinator that is killed.

The small versions run in CI on every push; the big ones need --runslow and
write a JSON summary to PRESAFE_LOAD_REPORT when it is set (the long-run
workflow collects them).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from presafe.chaos import ChaosConfig
from presafe.cli import submit
from presafe.coordinator import Coordinator, RunConfig
from presafe.job import Request, Result
from presafe.store import Store
from tests.double import DOUBLE, double_config

REPORT = os.environ.get("PRESAFE_LOAD_REPORT")


def report(name: str, data: dict) -> None:
    if not REPORT:
        return
    path = Path(REPORT)
    existing = json.loads(path.read_text()) if path.exists() else {}
    existing[name] = data
    path.write_text(json.dumps(existing, indent=1) + "\n", encoding="utf-8")


def write_requests(path: Path, n: int, max_tokens: int = 16) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for i in range(n):
            fh.write(
                json.dumps({"id": f"l{i:06d}", "prompt": f"p {i}", "max_tokens": max_tokens}) + "\n"
            )


# ---- store under concurrent writers ----------------------------------------------------------


def store_throughput(tmp_path: Path, n: int, writers: int, batch: int) -> dict:
    reqs = [Request(id=f"s{i}", prompt="p", max_tokens=4) for i in range(n)]
    path = tmp_path / "state.sqlite"
    with Store(path) as s:
        s.load_requests(reqs, "none")
    errors: list[BaseException] = []
    commits = [0] * writers
    rejected = [0] * writers

    def writer(k: int) -> None:
        try:
            with Store(path) as s:
                wid = f"w{k}"
                s.worker_started(wid, k, "double")
                while True:
                    leases = s.lease(wid, batch, lease_s=30.0)
                    if not leases:
                        if s.counts().finished:
                            return
                        time.sleep(0.005)
                        continue
                    for lease in leases:
                        ok = s.complete(
                            wid,
                            lease,
                            Result(lease.request.id, "t", 1, "length", compute_s=0.001),
                        )
                        if ok:
                            commits[k] += 1
                        else:
                            rejected[k] += 1
        except BaseException as exc:  # noqa: BLE001 - collected and re-raised below
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(k,)) for k in range(writers)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.perf_counter() - t0
    assert not errors, errors[:3]
    with Store(path) as s:
        assert s.result_count() == n and s.counts().done == n
        ids = [r.id for r in s.results()]
    assert len(set(ids)) == n and sum(commits) == n and sum(rejected) == 0
    return {
        "requests": n,
        "writers": writers,
        "batch": batch,
        "seconds": elapsed,
        "commits_per_s": n / elapsed,
        "per_writer": commits,
    }


def test_store_many_writers_small(tmp_path):
    r = store_throughput(tmp_path, n=2000, writers=8, batch=16)
    assert r["commits_per_s"] > 50, r
    assert sum(1 for c in r["per_writer"] if c > 0) >= 2, "the work was shared"


@pytest.mark.slow
def test_store_many_writers_big(tmp_path):
    out = {}
    for writers in (1, 4, 16, 64):
        d = tmp_path / str(writers)
        d.mkdir()
        r = store_throughput(d, n=20000, writers=writers, batch=16)
        out[str(writers)] = r
    report("store_throughput", out)
    assert all(r["commits_per_s"] > 100 for r in out.values()), out


# ---- many worker processes --------------------------------------------------------------------


def run_many_workers(tmp_path: Path, n: int, workers: int) -> dict:
    reqs = tmp_path / "r.jsonl"
    write_requests(reqs, n)
    job = tmp_path / "job"
    submit(reqs, job)
    cfg = RunConfig(
        workers=workers,
        backend=double_config(per_token_s=0.002, startup_s=0.1),
        batch_size=8,
        lease_s=3.0,
        grace_s=3.0,
        chaos=ChaosConfig(mean_interval_s=1.0, hard_fraction=0.5, seed=7),
    )
    t0 = time.time()
    r = Coordinator(job, cfg).run()
    wall = time.time() - t0
    assert r.finished
    with Store(job / "state.sqlite") as s:
        assert s.result_count() == n and s.counts().done == n
        ids = [x.id for x in s.results()]
        assert len(set(ids)) == n
        kinds = s.event_counts()
    return {
        "requests": n,
        "workers": workers,
        "wall_s": wall,
        "workers_total": r.status.workers_total,
        "kills_soft": r.kills_soft,
        "kills_hard": r.kills_hard,
        "wasted_fraction": r.status.wasted_fraction,
        "leases_reclaimed": kinds.get("lease_reclaimed", r.status.leases_reclaimed),
    }


def test_eight_workers_under_kills(tmp_path):
    r = run_many_workers(tmp_path, n=800, workers=8)
    assert r["workers_total"] >= 8 and r["kills_soft"] + r["kills_hard"] > 0


@pytest.mark.slow
def test_thirty_two_workers_under_kills(tmp_path):
    r = run_many_workers(tmp_path, n=40000, workers=32)
    report("many_workers", r)
    assert r["workers_total"] >= 32


# ---- failures ---------------------------------------------------------------------------------


def test_crashing_workers_are_replaced_and_the_job_finishes(tmp_path):
    reqs = tmp_path / "r.jsonl"
    write_requests(reqs, 240)
    job = tmp_path / "job"
    submit(reqs, job)
    # every worker dies abruptly when its third batch starts; the coordinator keeps replacing
    cfg = RunConfig(
        workers=2,
        backend=double_config(per_token_s=0.001, crash_at_batch=3),
        batch_size=8,
        lease_s=2.0,
        grace_s=2.0,
    )
    r = Coordinator(job, cfg).run()
    assert r.finished
    with Store(job / "state.sqlite") as s:
        workers = s.workers()
        crashed = [w for w in workers if (w["exit_reason"] or "").startswith("crash(")]
        assert len(crashed) >= 10, [w["exit_reason"] for w in workers]
        assert s.result_count() == 240
        # the leases of a crashed worker were reclaimed after expiry
        assert s.counts().leased == 0
    assert r.restarts >= 10 and r.status.leases_reclaimed > 0


def test_hung_worker_loses_its_leases_and_its_late_results_are_rejected(tmp_path):
    reqs = tmp_path / "r.jsonl"
    write_requests(reqs, 400)
    job = tmp_path / "job"
    submit(reqs, job)
    marker = tmp_path / "stall"
    cfg = RunConfig(
        workers=2,
        backend=double_config(per_token_s=0.001, stall_once_file=str(marker), stall_s=4.0),
        batch_size=16,
        lease_s=1.0,
        grace_s=2.0,
        max_batch_s=2.0,
    )
    r = Coordinator(job, cfg).run()
    assert r.finished
    with Store(job / "state.sqlite") as s:
        assert s.result_count() == 400
        kinds = s.event_counts()
    # the hung worker's renewal thread stopped renewing after max_batch_s, the other worker
    # reclaimed its 16 leases after they expired, and when the hung worker woke up every one
    # of its results was rejected
    assert r.status.leases_reclaimed >= 16, r.status
    assert r.status.results_rejected >= 1 and kinds.get("late_result_discarded", 0) >= 1
    assert r.status.rejected_s > 0


def test_killed_coordinator_leaves_a_consistent_job_that_resume_finishes(tmp_path):
    reqs = tmp_path / "r.jsonl"
    write_requests(reqs, 1500)
    job = tmp_path / "job"
    submit(reqs, job)
    cmd = [
        sys.executable,
        "-m",
        "presafe",
        "run",
        "--job",
        str(job),
        "--workers",
        "2",
        "--backend",
        DOUBLE,
        "--backend-opt",
        "per_token_s=0.01",
        "--batch-size",
        "8",
        "--lease-s",
        "2",
        "--grace-s",
        "2",
    ]
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent.parent)}
    proc = subprocess.Popen(cmd, env=env)
    deadline = time.time() + 60
    with Store(job / "state.sqlite") as s:
        while time.time() < deadline and s.counts().done < 40:
            time.sleep(0.1)
        assert s.counts().done >= 40, "the run never got going"
    proc.kill()
    proc.wait(timeout=30)
    # orphaned workers keep committing until the job ends or they are stopped; both are fine.
    # Ask them to stop so the resume below starts from a quiet state.
    with Store(job / "state.sqlite") as s:
        for w in s.workers():
            if w["exited_at"] is None:
                s.request_stop(w["worker_id"])
    time.sleep(2.5)
    with Store(job / "state.sqlite") as s:
        before = s.counts()
        assert before.done + before.pending + before.leased == 1500
        assert s.result_count() == before.done, "every done row has exactly one result"
    cfg = RunConfig(
        workers=2,
        backend=double_config(per_token_s=0.001),
        batch_size=16,
        lease_s=2.0,
        grace_s=2.0,
    )
    r = Coordinator(job, cfg).run()
    assert r.finished
    with Store(job / "state.sqlite") as s:
        assert s.result_count() == 1500 and s.counts().done == 1500
        ids = [x.id for x in s.results()]
        assert len(set(ids)) == 1500
