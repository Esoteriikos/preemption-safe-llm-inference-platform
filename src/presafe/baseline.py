"""The baseline: a plain batch script that restarts from scratch after any kill.

This is what a straightforward ``llm.generate(all_prompts)`` job looks like:
one process loads the model, decodes the whole file batch by batch, holds
the results in memory, and writes the output file at the end. Nothing is
saved before that, so an interruption at any point throws the whole attempt
away and the supervisor starts over. A preemption notice is no help either:
the script has no handler, so soft and hard kills both just end it.

The same fake backend and the same chaos schedule as the platform run,
which makes completion time and wasted work directly comparable.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .backends.base import BackendConfig, make_backend, never_stop
from .chaos import ChaosConfig, ChaosSchedule
from .job import iter_results, read_requests, write_jsonl

IS_WINDOWS = os.name == "nt"


def run_attempt(requests_path: Path, out: Path, backend_cfg: BackendConfig, batch_size: int) -> int:
    """One attempt, in this process: decode everything, then write the file."""
    requests = read_requests(requests_path)
    backend = make_backend(backend_cfg)
    backend.load()
    results = []
    for i in range(0, len(requests), batch_size):
        results.extend(backend.generate(requests[i : i + batch_size], never_stop))
    by_id = {r.id: r for r in results}
    write_jsonl(out, (by_id[r.id].to_line() for r in requests))
    return len(results)


@dataclass(slots=True)
class BaselineConfig:
    backend: BackendConfig = field(default_factory=BackendConfig)
    batch_size: int = 16
    chaos: ChaosConfig | None = None
    restart_delay_s: float = 0.0
    timeout_s: float | None = None
    poll_s: float = 0.2
    price_per_gpu_hour: float = 2.0
    verbose: bool = False


@dataclass(slots=True)
class BaselineResult:
    finished: bool
    wall_s: float
    attempts: int
    kills: int
    billed_s: float
    useful_s: float
    wasted_s: float
    wasted_fraction: float
    cost: float
    results: int
    timed_out: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "finished": self.finished,
            "wall_s": self.wall_s,
            "attempts": self.attempts,
            "kills": self.kills,
            "billed_s": self.billed_s,
            "useful_s": self.useful_s,
            "wasted_s": self.wasted_s,
            "wasted_fraction": self.wasted_fraction,
            "cost": self.cost,
            "results": self.results,
            "timed_out": self.timed_out,
        }


def attempt_command(requests_path: Path, out: Path, cfg: BaselineConfig) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "presafe",
        "baseline-attempt",
        str(requests_path),
        "--out",
        str(out),
    ]
    cmd += ["--batch-size", str(cfg.batch_size)]
    cmd += cfg.backend.to_args()
    return cmd


def run_baseline(requests_path: Path, out: Path, cfg: BaselineConfig) -> BaselineResult:
    """Supervise attempts until one writes the output file, or the timeout passes."""
    t0 = time.time()
    schedule = ChaosSchedule(cfg.chaos, t0) if cfg.chaos else None
    billed = 0.0
    attempts = 0
    kills = 0
    finished = False
    timed_out = False
    tmp_out = out.with_suffix(".attempt.jsonl")
    if tmp_out.exists():
        tmp_out.unlink()

    def log(msg: str) -> None:
        if cfg.verbose:
            print(f"[baseline] {msg}", file=sys.stderr, flush=True)

    while not finished and not timed_out:
        attempts += 1
        started = time.time()
        kwargs: dict[str, Any] = {}
        if IS_WINDOWS:
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        proc = subprocess.Popen(attempt_command(requests_path, tmp_out, cfg), **kwargs)
        log(f"attempt {attempts} started (pid {proc.pid})")
        killed = False
        while True:
            now = time.time()
            rc = proc.poll()
            if rc is not None:
                break
            if cfg.timeout_s is not None and now - t0 > cfg.timeout_s:
                timed_out = True
                proc.kill()
                proc.wait()
                break
            if schedule is not None and schedule.due(now):
                _, hard = schedule.draw(now, [str(proc.pid)])
                kills += 1
                killed = True
                log(f"{'hard' if hard else 'soft'} kill at {now - t0:.1f}s")
                if hard or IS_WINDOWS:
                    # a plain script has no handler, so a notice ends it the same way;
                    # on Windows a console break would also reach this process
                    proc.kill()
                else:
                    proc.send_signal(signal.SIGTERM)
                proc.wait()
                break
            time.sleep(cfg.poll_s)
        billed += time.time() - started
        if proc.returncode == 0 and tmp_out.exists() and not killed:
            finished = True
        elif not timed_out:
            log(f"attempt {attempts} lost after {time.time() - started:.1f}s")
            if cfg.restart_delay_s:
                time.sleep(cfg.restart_delay_s)

    useful = 0.0
    n = 0
    if finished:
        tmp_out.replace(out)
        for row in iter_results(out):
            useful += float(row.get("compute_s", 0.0))
            n += 1
    wasted = max(0.0, billed - useful)
    return BaselineResult(
        finished=finished,
        wall_s=time.time() - t0,
        attempts=attempts,
        kills=kills,
        billed_s=billed,
        useful_s=useful,
        wasted_s=wasted,
        wasted_fraction=(wasted / billed) if billed else 0.0,
        cost=billed / 3600.0 * cfg.price_per_gpu_hour,
        results=n,
        timed_out=timed_out,
    )


def format_baseline(r: BaselineResult) -> str:
    state = "finished" if r.finished else ("timed out" if r.timed_out else "failed")
    return "\n".join(
        [
            f"baseline {state} in {r.wall_s:.1f}s after {r.attempts} attempt(s), {r.kills} kill(s)",
            f"  gpu time   billed {r.billed_s:.1f}s  useful {r.useful_s:.1f}s"
            f"  wasted {r.wasted_s:.1f}s ({100 * r.wasted_fraction:.1f}%)",
            f"  cost       ${r.cost:.4f}",
            f"  results    {r.results}",
        ]
    )


def dump(r: BaselineResult) -> str:
    return json.dumps(r.to_dict(), indent=1)
