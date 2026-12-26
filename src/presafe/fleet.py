"""Fleet: one pool of workers shared by several jobs, with fair shares and budgets.

Each job has an owner, a weight and an optional budget in dollars (set at
submit time, kept in ``job.json``). Every ``tick_s`` the fleet looks at
every job's progress and spend, decides how many of its ``workers`` each
job should hold, and asks each job's coordinator to spawn or stop workers
to match. The share rule is weighted water-filling: capacity is split in
proportion to weight among jobs that still have work and budget left, a job
that needs fewer workers than its share (little work left) gives the rest
back, and rounding to whole workers favours the job that has had the least
worker time per unit of weight so far, so shares even out over a run. A
job whose spend reaches its budget gets no new workers, its running ones
are stopped with a notice, and the job records a ``budget_exhausted``
event; ``presafe resume`` with a raised budget continues it.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .backends.base import BackendConfig
from .chaos import ChaosConfig, ChaosSchedule
from .coordinator import Coordinator, RunConfig
from .job import JobDir, JobError
from .pools import PoolConfig
from .status import Status, compute_status
from .store import Store


@dataclass(slots=True)
class FleetConfig:
    workers: int = 2
    backend: BackendConfig = field(default_factory=BackendConfig)
    batch_size: int = 16
    lease_s: float = 30.0
    price_per_gpu_hour: float = 2.0
    chaos: ChaosConfig | None = None
    restart_delay_s: float = 0.0
    grace_s: float = 5.0
    tick_s: float = 0.5
    timeout_s: float | None = None
    quiet_workers: bool = True
    verbose: bool = False
    deadline_s: float | None = None  # recorded with the run; the status view reports against it
    hold_s: float = 30.0  # a worker handed to a job stays with it at least this long


@dataclass(slots=True)
class JobShare:
    name: str
    owner: str
    weight: float
    budget_usd: float | None
    total: int
    done: int
    spent_usd: float
    worker_s: float
    target: int
    alive: int
    finished: bool
    budget_exhausted: bool

    @property
    def active(self) -> bool:
        return not self.finished and not self.budget_exhausted

    def to_dict(self) -> dict[str, Any]:
        d = {k: getattr(self, k) for k in self.__slots__}  # type: ignore[attr-defined]
        d["active"] = self.active
        return d


def fair_shares(
    capacity: int, weights: dict[int, float], demand: dict[int, int]
) -> dict[int, float]:
    """Weighted water-filling: each job's share of the fleet, capped at its demand."""
    targets = {k: 0.0 for k in weights}
    left = float(capacity)
    open_jobs = {k for k, d in demand.items() if d > 0 and weights[k] > 0}
    while open_jobs and left > 1e-9:
        total_w = sum(weights[k] for k in open_jobs)
        capped = set()
        for k in open_jobs:
            fair = targets[k] + left * weights[k] / total_w
            if fair >= demand[k]:
                capped.add(k)
        if not capped:
            for k in open_jobs:
                targets[k] += left * weights[k] / total_w
            left = 0.0
            break
        for k in capped:
            left -= demand[k] - targets[k]
            targets[k] = float(demand[k])
        open_jobs -= capped
    return targets


def round_shares(
    fair: dict[int, float],
    spare: int,
    weights: dict[int, float],
    demand: dict[int, int],
    served: dict[int, float],
    floors: dict[int, int] | None = None,
) -> dict[int, int]:
    """Whole workers: each job's floor, then ``spare`` more to the jobs with a
    fractional share, least worker time per unit of weight first."""
    out = dict(floors) if floors is not None else {k: int(v) for k, v in fair.items()}
    if spare > 0:
        candidates = [k for k in fair if fair[k] - out[k] > 1e-9 and out[k] < demand.get(k, 0)]
        candidates.sort(key=lambda k: (served.get(k, 0.0) / weights[k], -(fair[k] - out[k])))
        for k in candidates[:spare]:
            out[k] += 1
    return out


def share_targets(
    capacity: int,
    weights: dict[str, float],
    demand: dict[str, int],
    served: dict[str, float],
) -> dict[str, int]:
    """Whole workers per job: weighted water-filling, then largest-remainder rounding
    that favours the job with the least worker time per unit of weight so far.

    ``demand`` caps a job (workers it can use), ``served`` is worker seconds so far.
    """
    fair = fair_shares(capacity, weights, demand)  # type: ignore[arg-type]
    floors = {k: int(v) for k, v in fair.items()}
    spare = int(round(sum(fair.values()))) - sum(floors.values())
    return round_shares(fair, spare, weights, demand, served, floors)  # type: ignore[arg-type]


def hold_targets(
    wanted: dict[int, int],
    current: dict[int, int],
    raised_at: dict[int, float],
    now: float,
    hold_s: float,
    capacity: int,
    weights: dict[int, float],
    demand: dict[int, int],
    served: dict[int, float],
) -> dict[int, int]:
    """``wanted`` with one rule added: a job keeps a worker it was given less than
    ``hold_s`` ago. Without it, whole-worker rounding passes a spare slot between
    jobs every tick, and each hand-over costs a model load that produces nothing.
    The other jobs keep the whole workers their weight entitles them to and share
    whatever the held workers leave; repeated until no job with work left loses a
    worker inside its hold."""
    fair = fair_shares(capacity, weights, demand)
    held: dict[int, int] = {}
    out = dict(wanted)
    for _ in range(len(wanted) + 1):
        newly = {
            i: current[i]
            for i in out
            if i not in held
            and out[i] < current.get(i, 0)
            and i in demand
            and now - raised_at.get(i, float("-inf")) < hold_s
        }
        if not newly:
            return out
        held.update(newly)
        rest = [i for i in weights if i not in held]
        left = capacity - sum(held.values())
        floors: dict[int, int] = {}
        for i in sorted(rest, key=lambda i: -fair[i]):
            floors[i] = min(int(fair[i]), max(0, left - sum(floors.values())))
        spare = left - sum(floors.values())
        sub = round_shares(
            {i: fair[i] for i in rest},
            spare,
            {i: weights[i] for i in rest},
            {i: demand[i] for i in rest if i in demand},
            {i: served.get(i, 0.0) for i in rest},
            floors,
        )
        out = {**{i: 0 for i in wanted}, **sub, **held}
    return out


class Fleet:
    def __init__(self, jobs: list[Path], cfg: FleetConfig) -> None:
        if not jobs:
            raise JobError("a fleet needs at least one job")
        self.cfg = cfg
        self.raised_at: dict[int, float] = {}
        self.jobs = [JobDir(p) for p in jobs]
        self.meta = [j.read_meta() for j in self.jobs]
        self.stores: list[Store] = []
        self.coordinators: list[Coordinator] = []
        self.exhausted: set[int] = set()
        self.kills_soft = 0
        self.kills_hard = 0
        self.ticks = 0

    def log(self, msg: str) -> None:
        if self.cfg.verbose:
            print(f"[fleet] {msg}", file=sys.stderr, flush=True)

    def _coordinator(self, job: JobDir) -> Coordinator:
        cfg = self.cfg
        pool = PoolConfig(
            name="default",
            workers=0,
            max_workers=cfg.workers,
            price_per_gpu_hour=cfg.price_per_gpu_hour,
            backend=cfg.backend,
        )
        run_cfg = RunConfig(
            workers=0,
            backend=cfg.backend,
            batch_size=cfg.batch_size,
            lease_s=cfg.lease_s,
            restart_delay_s=cfg.restart_delay_s,
            grace_s=cfg.grace_s,
            poll_s=cfg.tick_s,
            price_per_gpu_hour=cfg.price_per_gpu_hour,
            quiet_workers=cfg.quiet_workers,
            verbose=cfg.verbose,
            pools=[pool],
        )
        co = Coordinator(job.root, run_cfg)
        co.started = True
        return co

    def shares(self, now: float) -> list[JobShare]:
        out = []
        for i, (meta, store, co) in enumerate(
            zip(self.meta, self.stores, self.coordinators, strict=True)
        ):
            st = compute_status(store, self.cfg.price_per_gpu_hour, now=now)
            budget = meta.get("budget_usd")
            exhausted = i in self.exhausted or (budget is not None and st.cost >= budget)
            out.append(
                JobShare(
                    name=meta["name"],
                    owner=meta.get("owner", ""),
                    weight=float(meta.get("weight", 1.0)),
                    budget_usd=budget,
                    total=st.total,
                    done=st.done,
                    spent_usd=st.cost,
                    worker_s=st.billed_s,
                    target=co.targets["default"],
                    alive=len(co.alive_in("default")),
                    finished=st.finished,
                    budget_exhausted=exhausted and not st.finished,
                )
            )
        return out

    def plan(self, shares: list[JobShare], now: float | None = None) -> dict[int, int]:
        now = time.time() if now is None else now
        weights = {i: s.weight for i, s in enumerate(shares) if s.active}
        demand = {
            i: max(1, -(-(s.total - s.done) // self.cfg.batch_size))
            for i, s in enumerate(shares)
            if s.active
        }
        served = {i: s.worker_s for i, s in enumerate(shares) if s.active}
        wanted = share_targets(self.cfg.workers, weights, demand, served)
        wanted = {i: wanted.get(i, 0) for i in range(len(shares))}
        current = {i: s.target for i, s in enumerate(shares)}
        targets = hold_targets(
            wanted,
            current,
            self.raised_at,
            now,
            self.cfg.hold_s,
            self.cfg.workers,
            weights,
            demand,
            served,
        )
        for i, t in targets.items():
            if t > current.get(i, 0):
                self.raised_at[i] = now
        return targets

    def chaos_step(self, schedule: ChaosSchedule | None, now: float) -> None:
        if schedule is None or not schedule.due(now):
            return
        candidates = [
            (i, w)
            for i, co in enumerate(self.coordinators)
            for w, wp in co.procs.items()
            if not wp.stopping and wp.proc.poll() is None
        ]
        if not candidates:
            schedule.next_at = now + self.cfg.tick_s
            return
        victim, hard = schedule.draw(now, [f"{i}:{w}" for i, w in candidates])
        i, w = victim.split(":", 1)
        co, store = self.coordinators[int(i)], self.stores[int(i)]
        wp = co.procs[w]
        if hard:
            self.kills_hard += 1
            store.add_event("kill_hard", w, now=now)
            co.hard_kill(wp)
        else:
            self.kills_soft += 1
            store.add_event("kill_soft", w, now=now)
            co.soft_kill(store, wp, now)

    def run(self) -> dict[str, Any]:
        cfg = self.cfg
        t0 = time.time()
        timed_out = False
        interrupted = False
        self.stores = [Store(j.state_file) for j in self.jobs]
        self.coordinators = [self._coordinator(j) for j in self.jobs]
        run_ids = [
            s.start_run(
                {
                    "fleet": True,
                    "workers": cfg.workers,
                    "jobs": len(self.jobs),
                    "deadline_s": cfg.deadline_s,
                },
                now=t0,
            )
            for s in self.stores
        ]
        schedule = ChaosSchedule(cfg.chaos, t0) if cfg.chaos else None
        history: list[dict[str, Any]] = []
        try:
            while True:
                now = time.time()
                for co, store in zip(self.coordinators, self.stores, strict=True):
                    co.reap(store, now)
                shares = self.shares(now)
                for i, s in enumerate(shares):
                    if s.budget_exhausted and i not in self.exhausted:
                        self.exhausted.add(i)
                        self.stores[i].add_event(
                            "budget_exhausted",
                            detail={"spent_usd": s.spent_usd, "budget_usd": s.budget_usd},
                            now=now,
                        )
                        self.log(f"{s.name}: budget ${s.budget_usd} reached, stopping its workers")
                if all(not s.active for s in shares):
                    break
                if cfg.timeout_s is not None and now - t0 > cfg.timeout_s:
                    timed_out = True
                    break
                targets = self.plan(shares, now)
                for i, co in enumerate(self.coordinators):
                    if co.targets["default"] != targets[i]:
                        self.log(
                            f"{shares[i].name}: {co.targets['default']} -> {targets[i]} workers"
                        )
                    co.targets["default"] = targets[i]
                    co.fill_pools(self.stores[i], now)
                self.chaos_step(schedule, now)
                self.ticks += 1
                history.append(
                    {
                        "t": now - t0,
                        "targets": [targets[i] for i in range(len(shares))],
                        "done": [s.done for s in shares],
                        "spent_usd": [round(s.spent_usd, 6) for s in shares],
                    }
                )
                time.sleep(cfg.tick_s)
        except KeyboardInterrupt:
            interrupted = True
        finally:
            end = time.time()
            for co, store in zip(self.coordinators, self.stores, strict=True):
                co.shutdown(store, end)
            end = time.time()
            for store, run_id in zip(self.stores, run_ids, strict=True):
                store.finish_run(run_id, now=end)
        shares = self.shares(end)
        statuses = [compute_status(s, cfg.price_per_gpu_hour, now=end) for s in self.stores]
        for s in self.stores:
            s.close()
        return {
            "finished": all(s.finished for s in shares),
            "wall_s": end - t0,
            "workers": cfg.workers,
            "ticks": self.ticks,
            "kills_soft": self.kills_soft,
            "kills_hard": self.kills_hard,
            "timed_out": timed_out,
            "interrupted": interrupted,
            "jobs": [
                {**s.to_dict(), "job": str(j.root), "status": st.to_dict()}
                for s, j, st in zip(shares, self.jobs, statuses, strict=True)
            ],
            "history": history,
        }


def format_fleet(result: dict[str, Any]) -> str:
    lines = [
        f"fleet of {result['workers']} workers: "
        f"{'finished' if result['finished'] else 'stopped'} after {result['wall_s']:.1f}s"
    ]
    total_ws = sum(j["worker_s"] for j in result["jobs"]) or 1.0
    total_w = sum(j["weight"] for j in result["jobs"]) or 1.0
    for j in result["jobs"]:
        if j["finished"]:
            state = "finished"
        elif j["budget_exhausted"]:
            state = "budget exhausted"
        else:
            state = "unfinished"
        budget = f"${j['budget_usd']:.2f}" if j["budget_usd"] is not None else "none"
        lines.append(
            f"  {j['name']:<16} owner {j['owner'] or '-':<10} weight {j['weight']:<4g}"
            f" {j['done']:>6}/{j['total']:<6} {state:<17} spent ${j['spent_usd']:.4f}"
            f" budget {budget:<8} share {100 * j['worker_s'] / total_ws:5.1f}%"
            f" (weight {100 * j['weight'] / total_w:5.1f}%)"
        )
    return "\n".join(lines)


def dump(result: dict[str, Any]) -> str:
    return json.dumps(result, indent=1, default=str)


__all__ = ["Fleet", "FleetConfig", "JobShare", "Status", "format_fleet", "share_targets"]
