"""Coordinator: keeps worker pools filled on a job until every request is done.

It spawns workers as subprocesses of this interpreter, one pool at a time,
replaces any that exit while work remains (after ``restart_delay_s``, the
time a replacement GPU takes to arrive), kills them on the chaos schedule
when chaos is on, and, when a deadline is set, re-plans the pool sizes
every ``replan_s`` seconds from the measured throughput and waste of each
pool. The coordinator holds no job state: everything is in the state file,
so killing the coordinator too and running ``presafe resume`` later
continues from the last committed result.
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

from .backends.base import BackendConfig
from .chaos import ChaosConfig, ChaosSchedule, ChaosTrace, TraceKill
from .job import JobDir
from .pools import Plan, PoolConfig, PoolEstimate, plan
from .status import Status, compute_status
from .store import Store
from .worker import new_worker_id

IS_WINDOWS = os.name == "nt"
MIN_RESULTS_TO_TRUST = 8  # results a pool must have before its measured rate replaces the prior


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
    pools: list[PoolConfig] = field(default_factory=list)
    deadline_s: float | None = None
    replan_s: float = 30.0
    chaos_trace: list[TraceKill] = field(default_factory=list)
    chaos_seed: int = 0
    max_batch_s: float | None = None

    def effective_pools(self) -> list[PoolConfig]:
        if self.pools:
            return self.pools
        return [
            PoolConfig(
                name="default",
                workers=self.workers,
                max_workers=max(self.workers, 1),
                price_per_gpu_hour=self.price_per_gpu_hour,
                backend=self.backend,
            )
        ]

    def params(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "workers": self.workers,
            "backend": self.backend.name,
            "model": self.backend.model,
            "backend_opts": dict(self.backend.extra),
            "batch_size": self.batch_size,
            "lease_s": self.lease_s,
            "restart_delay_s": self.restart_delay_s,
            "grace_s": self.grace_s,
            "price_per_gpu_hour": self.price_per_gpu_hour,
            "deadline_s": self.deadline_s,
            "pools": [p.to_dict() for p in self.effective_pools()],
        }
        if self.chaos_trace:
            d["chaos_trace"] = [
                {"t_s": k.t_s, "kind": "hard" if k.hard else "soft", "pool": k.pool}
                for k in self.chaos_trace
            ]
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
    pool: str
    proc: subprocess.Popen[bytes]
    started: float
    soft_killed_at: float | None = None
    we_killed: str | None = None  # "soft" | "hard" | "scaled"

    @property
    def stopping(self) -> bool:
        return self.we_killed is not None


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
    plans: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = {
            "finished": self.finished,
            "wall_s": self.wall_s,
            "kills_soft": self.kills_soft,
            "kills_hard": self.kills_hard,
            "restarts": self.restarts,
            "timed_out": self.timed_out,
            "interrupted": self.interrupted,
            "plans": self.plans,
        }
        d.update(self.status.to_dict())
        return d


def worker_command(job: Path, worker_id: str, cfg: RunConfig, pool: PoolConfig) -> list[str]:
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
        "--pool",
        pool.name,
        "--price-per-gpu-hour",
        str(pool.price_per_gpu_hour),
    ]
    if cfg.max_batch_s is not None:
        cmd += ["--max-batch-s", str(cfg.max_batch_s)]
    cmd += pool.backend.to_args()
    if cfg.quiet_workers:
        cmd.append("--quiet")
    return cmd


class Coordinator:
    def __init__(self, job: Path, cfg: RunConfig) -> None:
        self.job = JobDir(job)
        self.cfg = cfg
        self.pools = {p.name: p for p in cfg.effective_pools()}
        self.targets = {p.name: p.workers for p in self.pools.values()}
        self.procs: dict[str, WorkerProc] = {}
        self.next_spawn_at: dict[str, float] = {}
        self.kills_soft = 0
        self.kills_hard = 0
        self.restarts = 0
        self.plans: list[dict[str, Any]] = []

    def log(self, msg: str) -> None:
        if self.cfg.verbose:
            print(f"[coordinator] {msg}", file=sys.stderr, flush=True)

    # ---- process control ----------------------------------------------------------

    def alive_in(self, pool: str) -> list[WorkerProc]:
        return [wp for wp in self.procs.values() if wp.pool == pool and not wp.stopping]

    def spawn(
        self, store: Store, pool: PoolConfig, now: float, *, restart: bool = False
    ) -> WorkerProc:
        worker_id = new_worker_id()
        kwargs: dict[str, Any] = {}
        if IS_WINDOWS:
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        proc = subprocess.Popen(worker_command(self.job.root, worker_id, self.cfg, pool), **kwargs)
        # Register now, so a worker killed before its interpreter is up is still billed.
        store.worker_started(
            worker_id,
            proc.pid,
            pool.backend.name,
            now=now,
            pool=pool.name,
            price=pool.price_per_gpu_hour,
        )
        wp = WorkerProc(worker_id=worker_id, pool=pool.name, proc=proc, started=now)
        self.procs[worker_id] = wp
        if restart:
            self.restarts += 1
            store.add_event("worker_restart", worker_id, detail={"pool": pool.name}, now=now)
        self.log(f"spawned {worker_id} in pool {pool.name} (pid {proc.pid})")
        return wp

    def soft_kill(self, store: Store, wp: WorkerProc, now: float, kind: str = "soft") -> None:
        """Preemption notice. Signal where the platform allows it, flag the state file too."""
        wp.soft_killed_at = now
        wp.we_killed = kind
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

    @staticmethod
    def exit_reason(wp: WorkerProc, rc: int) -> str:
        if wp.we_killed == "hard":
            return "hard_kill"
        if wp.we_killed == "soft":
            return "soft_kill"
        if wp.we_killed == "scaled":
            return "scaled_down"
        return "exited" if rc == 0 else f"crash({rc})"

    def reap(self, store: Store, now: float) -> None:
        """Record exits; note when a replacement may start."""
        for worker_id, wp in list(self.procs.items()):
            rc = wp.proc.poll()
            if rc is None:
                if wp.soft_killed_at is not None and now - wp.soft_killed_at > self.cfg.grace_s:
                    self.log(f"{worker_id} ignored the notice for {self.cfg.grace_s}s; hard kill")
                    self.hard_kill(wp)
                continue
            reason = self.exit_reason(wp, rc)
            store.worker_exited(worker_id, reason, now=now)
            self.log(f"{worker_id} exited rc={rc} ({reason})")
            del self.procs[worker_id]
            if reason != "scaled_down":
                self.next_spawn_at[wp.pool] = max(
                    self.next_spawn_at.get(wp.pool, 0.0), now + self.cfg.restart_delay_s
                )

    def fill_pools(self, store: Store, now: float) -> None:
        """Spawn up to each pool's target; soft-stop extras above it."""
        for name, pool in self.pools.items():
            alive = self.alive_in(name)
            target = self.targets[name]
            if len(alive) < target and now >= self.next_spawn_at.get(name, 0.0):
                for _ in range(target - len(alive)):
                    self.spawn(store, pool, now, restart=bool(store.workers()) and self.started)
            elif len(alive) > target:
                for wp in alive[target:]:
                    self.log(f"scaling {name} down: stopping {wp.worker_id}")
                    store.add_event("scaled_down", wp.worker_id, detail={"pool": name}, now=now)
                    self.soft_kill(store, wp, now, kind="scaled")

    def chaos_step(
        self,
        store: Store,
        schedule: ChaosSchedule | ChaosTrace | None,
        now: float,
        pool: str | None,
    ) -> None:
        if schedule is None or not schedule.due(now):
            return
        if isinstance(schedule, ChaosTrace):
            pool = schedule.pool() or pool
        candidates = [
            w
            for w, wp in self.procs.items()
            if not wp.stopping and wp.proc.poll() is None and (pool is None or wp.pool == pool)
        ]
        if not candidates:
            schedule.next_at = now + self.cfg.poll_s
            return
        victim, hard = schedule.draw(now, candidates)
        wp = self.procs[victim]
        detail = {"pool": wp.pool}
        if hard:
            self.kills_hard += 1
            store.add_event("kill_hard", victim, detail=detail, now=now)
            self.hard_kill(wp)
        else:
            self.kills_soft += 1
            store.add_event("kill_soft", victim, detail=detail, now=now)
            self.soft_kill(store, wp, now)
        self.log(f"chaos: {'hard' if hard else 'soft'} kill {victim} ({wp.pool})")

    # ---- planning -----------------------------------------------------------------

    def estimates(self, store: Store, now: float) -> list[PoolEstimate]:
        stats = store.pool_stats(now)
        # startup is measured only on workers that finished loading; a pool without one
        # takes its prior, or the largest startup any pool has shown (a model load is a
        # model load), so an unmeasured pool never looks free to start
        known = [st["startup_ready_s"] for st in stats.values() if st["startup_ready_s"]]
        fallback = max(known) if known else 0.0
        out = []
        for name, pool in self.pools.items():
            st = stats.get(name)
            if st and st["startup_ready_s"] is not None:
                startup = st["startup_ready_s"]
            else:
                startup = pool.startup_prior_s or fallback
            # rate is measured on time after the model loaded; startup is costed separately
            running = (st["billed_s"] - st["startup_s"] * st["workers"]) if st else 0.0
            measured = st is not None and st["done"] >= MIN_RESULTS_TO_TRUST and running > 0
            if measured:
                rate = st["done"] / running
                waste = 0.0  # already inside the measured rate
            elif pool.rate_prior is not None:
                rate, waste = pool.rate_prior, pool.waste_prior
            else:
                # no information: keep the configured count by giving it a tiny rate with
                # min_workers pinned, so the planner cannot take it away or add to it
                rate, waste = 1e-9, 0.0
            est = PoolEstimate(
                name=name,
                price_per_gpu_hour=pool.price_per_gpu_hour,
                max_workers=pool.max_workers or 0,
                rate=rate,
                waste=waste,
                min_workers=0 if (measured or pool.rate_prior is not None) else self.targets[name],
                startup_s=startup,
                current=len(self.alive_in(name)),
            )
            if not (measured or pool.rate_prior is not None):
                est.max_workers = self.targets[name]
            out.append(est)
        return out

    def replan(self, store: Store, now: float, t0: float) -> Plan | None:
        if self.cfg.deadline_s is None:
            return None
        counts = store.counts(now)
        remaining = counts.total - counts.done
        time_left = max(1.0, self.cfg.deadline_s - (now - t0))
        ests = self.estimates(store, now)
        p = plan(remaining, time_left, ests)
        changed = {k: v for k, v in p.counts.items() if v != self.targets.get(k)}
        self.targets.update(p.counts)
        record = {"t": now - t0, **p.to_dict(), "changed": changed}
        self.plans.append(record)
        store.add_event("replan", detail=record, now=now)
        if changed:
            self.log(f"replan at {now - t0:.0f}s: {json.dumps(p.counts)} (finish {p.finish_s})")
        return p

    # ---- shutdown -----------------------------------------------------------------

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
            store.worker_exited(worker_id, self.exit_reason(wp, rc), now=now)
            del self.procs[worker_id]

    # ---- main loop ----------------------------------------------------------------

    def run(self) -> RunResult:
        cfg = self.cfg
        t0 = time.time()
        timed_out = False
        interrupted = False
        self.started = False
        with Store(self.job.state_file) as store:
            run_id = store.start_run(cfg.params(), now=t0)
            schedule: ChaosSchedule | ChaosTrace | None = None
            if cfg.chaos:
                schedule = ChaosSchedule(cfg.chaos, t0)
            elif cfg.chaos_trace:
                schedule = ChaosTrace(cfg.chaos_trace, t0, seed=cfg.chaos_seed)
            pool_schedules = {
                name: ChaosSchedule(p.chaos, t0) for name, p in self.pools.items() if p.chaos
            }
            next_plan = t0
            counts = store.counts(t0)
            try:
                if not counts.finished:
                    if cfg.deadline_s is not None:
                        self.replan(store, t0, t0)
                        next_plan = t0 + cfg.replan_s
                    self.fill_pools(store, t0)
                    self.started = True
                while True:
                    now = time.time()
                    self.reap(store, now)
                    counts = store.counts(now)
                    if counts.finished:
                        break
                    if cfg.timeout_s is not None and now - t0 > cfg.timeout_s:
                        timed_out = True
                        break
                    if cfg.deadline_s is not None and now >= next_plan:
                        self.replan(store, now, t0)
                        next_plan = now + cfg.replan_s
                    self.fill_pools(store, now)
                    self.chaos_step(store, schedule, now, None)
                    for name, sched in pool_schedules.items():
                        self.chaos_step(store, sched, now, name)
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
                plans=self.plans,
            )
