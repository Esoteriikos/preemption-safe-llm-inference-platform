"""Coordinator: keeps N workers alive on a job until every request is done.

It spawns workers as subprocesses of this interpreter, replaces any that
exit while work remains (after ``restart_delay_s``, the time a replacement
GPU takes to arrive), and, when chaos is on, kills them on the chaos
schedule. The coordinator holds no job state: everything is in the state
file, so killing the coordinator too and running ``presafe resume`` later
continues from the last committed result.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .backends.base import BackendConfig
from .chaos import ChaosConfig, ChaosSchedule
from .job import JobDir
from .status import Status, compute_status
from .store import Store
from .worker import new_worker_id

IS_WINDOWS = os.name == "nt"


@dataclass(slots=True)
class RunConfig:
    workers: int = 2
    backend: BackendConfig = field(default_factory=BackendConfig)
    batch_size: int = 16
    lease_s: float = 30.0
    chaos: ChaosConfig | None = None
    restart_delay_s: float = 0.0
    grace_s: float = 5.0
    poll_s: float = 0.2
    price_per_gpu_hour: float = 2.0
    timeout_s: float | None = None
    quiet_workers: bool = True
    verbose: bool = False

    def params(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "workers": self.workers,
            "backend": self.backend.name,
            "model": self.backend.model,
            "per_token_s": self.backend.per_token_s,
            "startup_s": self.backend.startup_s,
            "batch_size": self.batch_size,
            "lease_s": self.lease_s,
            "restart_delay_s": self.restart_delay_s,
            "grace_s": self.grace_s,
            "price_per_gpu_hour": self.price_per_gpu_hour,
        }
        if self.chaos:
            d["chaos"] = {
                "mean_interval_s": self.chaos.mean_interval_s,
                "hard_fraction": self.chaos.hard_fraction,
                "seed": self.chaos.seed,
                "max_kills": self.chaos.max_kills,
            }
        return d


@dataclass(slots=True)
class WorkerProc:
    worker_id: str
    proc: subprocess.Popen[bytes]
    started: float
    soft_killed_at: float | None = None
    we_killed: str | None = None  # "soft" | "hard"


@dataclass(slots=True)
class RunResult:
    finished: bool
    wall_s: float
    status: Status
    kills_soft: int
    kills_hard: int
    restarts: int
    timed_out: bool = False
    interrupted: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = {
            "finished": self.finished,
            "wall_s": self.wall_s,
            "kills_soft": self.kills_soft,
            "kills_hard": self.kills_hard,
            "restarts": self.restarts,
            "timed_out": self.timed_out,
            "interrupted": self.interrupted,
        }
        d.update(self.status.to_dict())
        return d


def worker_command(job: Path, worker_id: str, cfg: RunConfig) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "presafe",
        "worker",
        "--job",
        str(job),
        "--worker-id",
        worker_id,
        "--batch-size",
        str(cfg.batch_size),
        "--lease-s",
        str(cfg.lease_s),
    ]
    cmd += cfg.backend.to_args()
    if cfg.quiet_workers:
        cmd.append("--quiet")
    return cmd


class Coordinator:
    def __init__(self, job: Path, cfg: RunConfig) -> None:
        self.job = JobDir(job)
        self.cfg = cfg
        self.procs: dict[str, WorkerProc] = {}
        self.pending_restarts: list[float] = []
        self.kills_soft = 0
        self.kills_hard = 0
        self.restarts = 0

    def log(self, msg: str) -> None:
        if self.cfg.verbose:
            print(f"[coordinator] {msg}", file=sys.stderr, flush=True)

    # ---- process control ----------------------------------------------------------

    def spawn(self, store: Store, now: float, *, restart: bool = False) -> WorkerProc:
        worker_id = new_worker_id()
        kwargs: dict[str, Any] = {}
        if IS_WINDOWS:
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        proc = subprocess.Popen(worker_command(self.job.root, worker_id, self.cfg), **kwargs)
        # Register now, so a worker killed before its interpreter is up is still billed.
        store.worker_started(worker_id, proc.pid, self.cfg.backend.name, now=now)
        wp = WorkerProc(worker_id=worker_id, proc=proc, started=now)
        self.procs[worker_id] = wp
        if restart:
            self.restarts += 1
            store.add_event("worker_restart", worker_id, now=now)
        self.log(f"spawned {worker_id} pid {proc.pid}")
        return wp

    def soft_kill(self, store: Store, wp: WorkerProc, now: float) -> None:
        """Preemption notice. Signal where the platform allows it, flag the state file too."""
        wp.soft_killed_at = now
        wp.we_killed = "soft"
        store.request_stop(wp.worker_id)
        try:
            if IS_WINDOWS:
                wp.proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                wp.proc.send_signal(signal.SIGTERM)
        except (OSError, ValueError) as exc:
            self.log(f"signal to {wp.worker_id} failed ({exc!r}); relying on the stop flag")

    def hard_kill(self, wp: WorkerProc) -> None:
        if wp.we_killed is None:
            wp.we_killed = "hard"
        try:
            wp.proc.kill()
        except OSError:
            pass

    def reap(self, store: Store, now: float) -> None:
        """Record exits and schedule replacements."""
        for worker_id, wp in list(self.procs.items()):
            rc = wp.proc.poll()
            if rc is None:
                if wp.soft_killed_at is not None and now - wp.soft_killed_at > self.cfg.grace_s:
                    self.log(f"{worker_id} ignored the notice for {self.cfg.grace_s}s; hard kill")
                    self.hard_kill(wp)
                continue
            if wp.we_killed == "hard":
                reason = "hard_kill"
            elif wp.we_killed == "soft":
                reason = "soft_kill"
            elif rc == 0:
                reason = "exited"
            else:
                reason = f"crash({rc})"
            store.worker_exited(worker_id, reason, now=now)
            self.log(f"{worker_id} exited rc={rc} ({reason})")
            del self.procs[worker_id]
            if not store.counts(now).finished:
                self.pending_restarts.append(now + self.cfg.restart_delay_s)

    def chaos_step(self, store: Store, schedule: ChaosSchedule | None, now: float) -> None:
        if schedule is None or not schedule.due(now):
            return
        candidates = [
            w for w, wp in self.procs.items() if wp.we_killed is None and wp.proc.poll() is None
        ]
        if not candidates:
            schedule.next_at = now + self.cfg.poll_s
            return
        victim, hard = schedule.draw(now, candidates)
        wp = self.procs[victim]
        if hard:
            self.kills_hard += 1
            store.add_event("kill_hard", victim, now=now)
            self.hard_kill(wp)
        else:
            self.kills_soft += 1
            store.add_event("kill_soft", victim, now=now)
            self.soft_kill(store, wp, now)
        self.log(f"chaos: {'hard' if hard else 'soft'} kill {victim}")

    def shutdown(self, store: Store, now: float) -> None:
        """Ask every worker to stop, wait up to grace_s, then kill the rest."""
        for wp in self.procs.values():
            if wp.we_killed is None:
                self.soft_kill(store, wp, now)
        deadline = time.time() + self.cfg.grace_s
        while self.procs and time.time() < deadline:
            self.reap_no_restart(store)
            time.sleep(0.05)
        for wp in list(self.procs.values()):
            self.hard_kill(wp)
            try:
                wp.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        self.reap_no_restart(store)

    def reap_no_restart(self, store: Store) -> None:
        now = time.time()
        for worker_id, wp in list(self.procs.items()):
            rc = wp.proc.poll()
            if rc is None:
                continue
            reason = (
                "soft_kill" if wp.we_killed == "soft" else "hard_kill" if wp.we_killed else "exited"
            )
            if wp.we_killed is None and rc != 0:
                reason = f"crash({rc})"
            store.worker_exited(worker_id, reason, now=now)
            del self.procs[worker_id]

    # ---- main loop ----------------------------------------------------------------

    def run(self) -> RunResult:
        cfg = self.cfg
        t0 = time.time()
        timed_out = False
        interrupted = False
        with Store(self.job.state_file) as store:
            run_id = store.start_run(cfg.params(), now=t0)
            schedule = ChaosSchedule(cfg.chaos, t0) if cfg.chaos else None
            counts = store.counts(t0)
            try:
                if not counts.finished:
                    for _ in range(cfg.workers):
                        self.spawn(store, t0)
                while True:
                    now = time.time()
                    self.reap(store, now)
                    counts = store.counts(now)
                    if counts.finished:
                        break
                    if cfg.timeout_s is not None and now - t0 > cfg.timeout_s:
                        timed_out = True
                        break
                    due = [t for t in self.pending_restarts if t <= now]
                    if due:
                        self.pending_restarts = [t for t in self.pending_restarts if t > now]
                        for _ in due:
                            if len(self.procs) < cfg.workers:
                                self.spawn(store, now, restart=True)
                    self.chaos_step(store, schedule, now)
                    time.sleep(cfg.poll_s)
            except KeyboardInterrupt:
                interrupted = True
            finally:
                # Workers exit on their own once the job is finished; give them a moment,
                # then stop whatever is left.
                deadline = time.time() + cfg.grace_s
                while self.procs and time.time() < deadline and not interrupted and not timed_out:
                    self.reap_no_restart(store)
                    time.sleep(0.05)
                self.shutdown(store, time.time())
                end = time.time()
                store.finish_run(run_id, now=end)
            status = compute_status(store, cfg.price_per_gpu_hour, now=end)
            return RunResult(
                finished=status.finished,
                wall_s=end - t0,
                status=status,
                kills_soft=self.kills_soft,
                kills_hard=self.kills_hard,
                restarts=self.restarts,
                timed_out=timed_out,
                interrupted=interrupted,
            )
