"""Leasing requests that share a prompt prefix to the same worker saves prefill work.

Two workers run side by side on 200 requests in 4 groups whose 256-character
prefixes are interleaved in file order. The double's prefix cache holds 8
blocks of 64 characters, less than the 16 blocks the four prefixes need, so
without grouping a batch that mixes groups keeps evicting them.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

from presafe.cli import submit
from presafe.store import Store
from presafe.worker import Worker
from tests.double import double_config

GROUPS = 4
N = 200


def write_requests(path: Path) -> None:
    prefixes = [f"[{g}] " + (f"system prompt {g} " * 40)[:251] for g in range(GROUPS)]
    assert all(len(p) == 255 for p in prefixes)
    with path.open("w", encoding="utf-8") as fh:
        for i in range(N):
            prompt = prefixes[i % GROUPS] + f" question {i}"
            fh.write(json.dumps({"id": f"q{i}", "prompt": prompt, "max_tokens": 4}) + "\n")


def run_two_workers(job: Path) -> float:
    cfg = double_config(prefill_block_s=0.001, prefill_cache_blocks=8)
    workers = [Worker(job, cfg, batch_size=16, lease_s=10, quiet=True) for _ in range(2)]
    threads = [threading.Thread(target=w.run) for w in workers]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert all(w.exit_reason == "finished" for w in workers)
    with Store(job / "state.sqlite") as s:
        assert s.result_count() == N
        return s.result_stats()["compute_s"]


def test_grouping_cuts_prefill_work(tmp_path):
    reqs = tmp_path / "r.jsonl"
    write_requests(reqs)
    submit(reqs, tmp_path / "grouped", group_by="prefix:255")
    submit(reqs, tmp_path / "plain", group_by="none")
    grouped = run_two_workers(tmp_path / "grouped")
    plain = run_two_workers(tmp_path / "plain")
    assert grouped < plain / 3, f"grouped {grouped:.3f}s vs plain {plain:.3f}s"
    # a worker stays on a group until it runs out; the only switches are at the end of a
    # group and inside the few batches that were filled up from a second group
    grouped_runs, plain_runs = group_runs(tmp_path / "grouped"), group_runs(tmp_path / "plain")
    print(f"group switches: grouped {grouped_runs}, plain {plain_runs}")
    assert grouped_runs * 4 < plain_runs, (grouped_runs, plain_runs)


def group_runs(job: Path) -> int:
    """Group changes between consecutive results of each worker, summed over workers."""
    import sqlite3

    conn = sqlite3.connect(job / "state.sqlite")
    rows = conn.execute("SELECT worker_id, id FROM results ORDER BY finished_at, rowid").fetchall()
    conn.close()
    runs = 0
    last: dict[str, int] = {}
    for worker, rid in rows:
        group = int(rid[1:]) % GROUPS
        if last.get(worker) != group:
            runs += 1
            last[worker] = group
    return runs
