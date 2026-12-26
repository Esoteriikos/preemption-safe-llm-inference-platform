"""Shared piece of the cold-start and KV-tier scripts: one job, one hard kill, timings.

Runs a job on one worker, hard-kills it once after its first results, and
reads from the state file what a preemption costs: each worker's startup
(process start to model loaded), the time to the first committed result,
and the wall time of the first batch committed by the replacement worker,
which is where a warm KV cache shows.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from presafe.backends.base import BackendConfig
from presafe.chaos import ChaosConfig
from presafe.cli import submit
from presafe.coordinator import Coordinator, RunConfig
from presafe.store import Store


def run_with_one_kill(
    reqs: Path,
    job: Path,
    backend: BackendConfig,
    *,
    batch_size: int,
    lease_s: float,
    kill_after_s: float,
    group_by: str | None = None,
    price_per_gpu_hour: float = 2.0,
) -> dict[str, Any]:
    submit(reqs, job, group_by=group_by) if group_by else submit(reqs, job)
    cfg = RunConfig(
        workers=1,
        backend=backend,
        batch_size=batch_size,
        lease_s=lease_s,
        chaos=ChaosConfig(
            mean_interval_s=kill_after_s,
            hard_fraction=1.0,
            min_interval_s=kill_after_s,
            max_kills=1,
        ),
        grace_s=10.0,
        price_per_gpu_hour=price_per_gpu_hour,
    )
    r = Coordinator(job, cfg).run()
    with Store(job / "state.sqlite") as s:
        workers = s.workers()
        run_start = min(w["started_at"] for w in workers)
        startups = [w["ready_at"] - w["started_at"] for w in workers if w["ready_at"] is not None]
        rows = s._conn.execute(
            "SELECT worker_id, finished_at, compute_s FROM results ORDER BY finished_at"
        ).fetchall()
        first_result_s = rows[0]["finished_at"] - run_start if rows else None
        kills = s.events("kill_hard")
        after_kill: dict[str, Any] = {}
        if kills:
            killed_at = kills[0]["ts"]
            replacement = [
                w for w in workers if w["started_at"] >= killed_at and w["ready_at"] is not None
            ]
            if replacement:
                w = min(replacement, key=lambda w: w["started_at"])
                mine = [row for row in rows if row["worker_id"] == w["worker_id"]]
                if mine:
                    # the first batch's results all commit within one generate call, so the
                    # earliest commit time is the end of the first batch
                    after_kill = {
                        "replacement_startup_s": w["ready_at"] - w["started_at"],
                        "first_batch_s_after_restart": mine[0]["finished_at"] - w["ready_at"],
                    }
    st = r.status
    return {
        "finished": r.finished,
        "wall_s": r.wall_s,
        "workers_started": len(workers),
        "startup_s_mean": sum(startups) / len(startups) if startups else None,
        "startup_s_each": startups,
        "first_result_s": first_result_s,
        "tokens": st.tokens,
        "tokens_per_s": st.tokens_per_s,
        "billed_s": st.billed_s,
        "useful_s": st.useful_s,
        "wasted_s": st.wasted_s,
        "cost": st.cost,
        **after_kill,
    }
