"""Kill workers at random while a job runs; every request must end with exactly one result.

The small case always runs. The 10,000-request case is the one the README
reports; run it with ``pytest --runslow tests/test_chaos.py``. Set
PRESAFE_CHAOS_REPORT to a path to write the summary as JSON.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import pytest

from presafe.chaos import ChaosConfig, ChaosSchedule
from presafe.cli import submit
from presafe.coordinator import Coordinator, RunConfig
from presafe.job import iter_results, write_jsonl
from presafe.store import Store
from tests.double import double_config


def test_schedule_is_reproducible_and_respects_hard_fraction():
    cfg = ChaosConfig(mean_interval_s=1.0, hard_fraction=0.25, seed=7)
    a, b = ChaosSchedule(cfg, 0.0), ChaosSchedule(cfg, 0.0)
    assert a.next_at == b.next_at
    draws_a = [a.draw(float(i), ["x", "y"]) for i in range(2000)]
    draws_b = [b.draw(float(i), ["x", "y"]) for i in range(2000)]
    assert draws_a == draws_b
    hard = sum(1 for _, h in draws_a if h) / len(draws_a)
    assert 0.2 < hard < 0.3
    gaps = []
    s = ChaosSchedule(cfg, 0.0)
    for _ in range(2000):
        prev = s.next_at
        s.draw(prev, ["x"])
        gaps.append(s.next_at - prev)
    assert 0.9 < sum(gaps) / len(gaps) < 1.1


def test_max_kills_stops_the_schedule():
    s = ChaosSchedule(ChaosConfig(mean_interval_s=0.1, seed=1, max_kills=2), 0.0)
    assert s.due(1e9)
    s.draw(1e9, ["x"])
    s.draw(1e9, ["x"])
    assert not s.due(1e9)


def test_bad_chaos_config():
    with pytest.raises(ValueError):
        ChaosConfig(mean_interval_s=0)
    with pytest.raises(ValueError):
        ChaosConfig(mean_interval_s=1, hard_fraction=1.5)


def write_job_requests(path: Path, n: int) -> None:
    write_jsonl(
        path,
        (
            json.dumps(
                {"id": f"c{i:06d}", "prompt": f"chaos prompt {i}", "max_tokens": 8 + (i * 7) % 56}
            )
            for i in range(n)
        ),
    )


def run_job(job: Path, reqs: Path, chaos: ChaosConfig | None, per_token_s: float) -> dict:
    submit(reqs, job)
    cfg = RunConfig(
        workers=4,
        backend=double_config(per_token_s=per_token_s, startup_s=0.2),
        batch_size=16,
        lease_s=1.0,
        chaos=chaos,
        grace_s=0.5,
        restart_delay_s=0.1,
        timeout_s=600,
    )
    result = Coordinator(job, cfg).run()
    assert result.finished, f"job did not finish: {result.to_dict()}"
    return result.to_dict()


def rows(job: Path) -> list[tuple]:
    with Store(job / "state.sqlite") as s:
        return [(r.id, r.text, r.tokens, r.finish_reason) for r in s.results()]


def chaos_run(tmp_path: Path, n: int, report: Path | None) -> None:
    reqs = tmp_path / "requests.jsonl"
    write_job_requests(reqs, n)
    chaos = ChaosConfig(mean_interval_s=0.6, hard_fraction=0.5, seed=42)
    t0 = time.time()
    with_chaos = run_job(tmp_path / "chaos", reqs, chaos, per_token_s=0.001)
    without = run_job(tmp_path / "plain", reqs, None, per_token_s=0.0)

    with Store(tmp_path / "chaos" / "state.sqlite") as s:
        assert s.result_count() == n, "exactly one result row per request"
        assert s.counts().done == n and s.counts().leased == 0
        ids = [r.id for r in s.results()]
        assert len(ids) == len(set(ids)) == n
        kinds = s.event_counts()
        workers = s.workers()
    # the exported file has one line per request, in request order
    from presafe.cli import main

    assert main(["results", "--job", str(tmp_path / "chaos")]) == 0
    exported = list(iter_results(tmp_path / "chaos" / "results.jsonl"))
    assert [e["id"] for e in exported] == [f"c{i:06d}" for i in range(n)]

    assert rows(tmp_path / "chaos") == rows(tmp_path / "plain"), (
        "results differ from the chaos-off run"
    )

    kills = with_chaos["kills_soft"] + with_chaos["kills_hard"]
    assert kills > 0 and with_chaos["kills_hard"] > 0 and with_chaos["kills_soft"] > 0, with_chaos
    assert with_chaos["wasted_s"] > 0 and with_chaos["billed_s"] > with_chaos["useful_s"]
    hard_killed = [w for w in workers if w["exit_reason"] == "hard_kill"]
    assert len(hard_killed) == with_chaos["kills_hard"]

    summary = {
        "requests": n,
        "results": n,
        "duplicates": 0,
        "gaps": 0,
        "kills_soft": with_chaos["kills_soft"],
        "kills_hard": with_chaos["kills_hard"],
        "worker_restarts": with_chaos["worker_restarts"],
        "workers_total": with_chaos["workers_total"],
        "leases_reclaimed": kinds.get("lease_reclaimed", 0),
        "leases_released": kinds.get("lease_released", 0),
        "results_rejected": kinds.get("late_result_discarded", 0),
        "retried_results": with_chaos["retried_results"],
        "wall_s_chaos": with_chaos["wall_s"],
        "wall_s_no_chaos": without["wall_s"],
        "billed_s": with_chaos["billed_s"],
        "useful_s": with_chaos["useful_s"],
        "startup_s": with_chaos["startup_s"],
        "wasted_s": with_chaos["wasted_s"],
        "wasted_fraction": with_chaos["wasted_fraction"],
        "results_equal_chaos_off_run": True,
        "config": {
            "workers": 4,
            "batch_size": 16,
            "lease_s": 1.0,
            "per_token_s": 0.001,
            "startup_s": 0.2,
            "grace_s": 0.5,
            "restart_delay_s": 0.1,
            "chaos_mean_interval_s": 0.6,
            "chaos_hard_fraction": 0.5,
            "chaos_seed": 42,
        },
        "machine": {
            "platform": platform.platform(),
            "cpu": platform.processor(),
            "python": sys.version.split()[0],
            "commit": git_commit(),
        },
        "test_wall_s": time.time() - t0,
    }
    print("\nchaos summary:", json.dumps(summary, indent=1))
    if report:
        report.parent.mkdir(parents=True, exist_ok=True)
        with report.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(summary, indent=1) + "\n")


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def test_chaos_small(tmp_path):
    chaos_run(tmp_path, int(os.environ.get("PRESAFE_CHAOS_N", "1500")), None)


@pytest.mark.slow
def test_chaos_10k(tmp_path):
    report = os.environ.get("PRESAFE_CHAOS_REPORT")
    keep = os.environ.get("PRESAFE_CHAOS_JOB_DIR")  # keep the job directories here
    where = Path(keep) if keep else tmp_path
    where.mkdir(parents=True, exist_ok=True)
    chaos_run(where, 10_000, Path(report) if report else None)
