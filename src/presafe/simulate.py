"""Interruption simulator: what a job costs under a kill schedule, before running it.

A discrete-event model of the platform as the worker and coordinator
implement it: workers start (billed from spawn), load the model, lease
batches in file order, decode every active sequence one token per step
(the step takes ``per_token_s`` whatever the batch holds, the shape of GPU
decoding), commit each result as its sequence finishes, and renew their
leases every ``lease_s / 3``. A soft kill stops a worker at the next step
boundary; finished sequences are committed, the rest released at once. A
hard kill ends the worker on the spot; its leases expire ``lease_s`` after
the last renewal and are then reclaimed by another worker. The coordinator
polls every ``poll_s``, starts a replacement ``restart_delay_s`` after an
exit, and draws kills from the same ``ChaosSchedule`` the real coordinator
uses (same seed, same kill times) or replays a recorded trace.

The output has the fields of ``presafe status``: wall time, billed, useful
and wasted GPU seconds, startup, cost, kills, workers started, retried
results and reclaimed leases. ``tests/test_simulate.py`` checks it against
runs of the real worker processes with the deterministic test engine.
"""

from __future__ import annotations

import dataclasses
import heapq
import itertools
from dataclasses import dataclass, field
from typing import Any

from .chaos import ChaosConfig, ChaosSchedule, ChaosTrace, TraceKill


@dataclass(slots=True)
class SimConfig:
    lengths: list[int]  # tokens each request produces, in file order
    workers: int = 2
    batch_size: int = 16
    lease_s: float = 30.0
    per_token_s: float = 0.01  # one decode step for the whole batch
    prefill_s: float = 0.0  # per request, before the first step of its batch
    startup_s: float = 0.0  # process start to model loaded
    chaos: ChaosConfig | None = None
    trace: list[TraceKill] = field(default_factory=list)
    chaos_seed: int = 0
    restart_delay_s: float = 0.0
    grace_s: float = 5.0
    poll_s: float = 0.2
    price_per_gpu_hour: float = 2.0
    commit_s: float = 0.0  # store overhead per committed result, measured or 0
    timeout_s: float | None = None

    def params(self) -> dict[str, Any]:
        d = {
            "requests": len(self.lengths),
            "tokens": sum(self.lengths),
            "workers": self.workers,
            "batch_size": self.batch_size,
            "lease_s": self.lease_s,
            "per_token_s": self.per_token_s,
            "prefill_s": self.prefill_s,
            "startup_s": self.startup_s,
            "restart_delay_s": self.restart_delay_s,
            "grace_s": self.grace_s,
            "price_per_gpu_hour": self.price_per_gpu_hour,
            "commit_s": self.commit_s,
        }
        if self.chaos:
            d["chaos"] = {
                "mean_interval_s": self.chaos.mean_interval_s,
                "hard_fraction": self.chaos.hard_fraction,
                "seed": self.chaos.seed,
                "max_kills": self.chaos.max_kills,
            }
        if self.trace:
            d["trace_kills"] = len(self.trace)
        return d


@dataclass(slots=True)
class SimResult:
    finished: bool
    wall_s: float
    done: int
    total: int
    billed_s: float
    useful_s: float
    startup_s: float
    rejected_s: float
    wasted_s: float
    wasted_fraction: float
    cost: float
    kills_soft: int
    kills_hard: int
    workers_total: int
    retried_results: int
    leases_reclaimed: int
    leases_released: int
    batches: int

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(slots=True)
class _Req:
    idx: int
    length: int
    state: str = "pending"  # pending | leased | done
    owner: int | None = None
    expires: float = 0.0
    attempts: int = 0
    compute: float = 0.0  # decode time attributed to the current attempt


@dataclass(slots=True)
class _Worker:
    id: int
    spawned: float
    ready: float | None = None
    exited: float | None = None
    batch: list[_Req] = field(default_factory=list)
    batch_start: float = 0.0  # time of the first decode step
    step: int = 0  # steps completed in the current batch
    stopping: bool = False
    soft_at: float | None = None
    renewed: float = 0.0
    gen: int = 0  # bumps when a batch ends, so stale step events are ignored


# event kinds, in tie order
_READY, _STEP, _LEASE, _SPAWN, _KILL, _POLL = range(6)


class Simulator:
    def __init__(self, cfg: SimConfig) -> None:
        self.cfg = cfg
        self.reqs = [_Req(i, n) for i, n in enumerate(cfg.lengths)]
        self.events: list[tuple[float, int, int, int, int]] = []
        self.seq = itertools.count()
        self.workers: dict[int, _Worker] = {}
        self.next_worker = itertools.count()
        self.now = 0.0
        self.done = 0
        self.useful_s = 0.0
        self.rejected_s = 0.0
        self.kills_soft = 0
        self.kills_hard = 0
        self.retried = 0
        self.reclaimed = 0
        self.released = 0
        self.batches = 0
        self.last_commit = 0.0
        self.cursor = 0  # first request that may still be pending (file order)
        self.schedule: ChaosSchedule | ChaosTrace | None = None
        if cfg.chaos:
            self.schedule = ChaosSchedule(cfg.chaos, 0.0)
        elif cfg.trace:
            self.schedule = ChaosTrace(cfg.trace, 0.0, seed=cfg.chaos_seed)

    # ---- helpers --------------------------------------------------------------------

    def push(self, t: float, kind: int, worker: int = -1, gen: int = 0) -> None:
        heapq.heappush(self.events, (t, kind, next(self.seq), worker, gen))

    def alive(self) -> list[_Worker]:
        return [w for w in self.workers.values() if w.exited is None and not w.stopping]

    def spawn(self) -> None:
        w = _Worker(next(self.next_worker), self.now)
        self.workers[w.id] = w
        self.push(self.now + self.cfg.startup_s, _READY, w.id)

    def available(self) -> list[_Req]:
        out: list[_Req] = []
        for r in self.reqs[self.cursor :]:
            if r.state == "pending" or (r.state == "leased" and r.expires <= self.now):
                out.append(r)
                if len(out) == self.cfg.batch_size:
                    break
        while self.cursor < len(self.reqs) and self.reqs[self.cursor].state == "done":
            self.cursor += 1
        return out

    # ---- worker life ----------------------------------------------------------------

    def on_ready(self, w: _Worker) -> None:
        w.ready = self.now
        w.renewed = self.now
        self.try_lease(w)

    def try_lease(self, w: _Worker) -> None:
        if w.exited is not None or w.stopping:
            return
        batch = self.available()
        if not batch:
            if self.done >= len(self.reqs):
                self.exit(w)
            else:
                self.push(self.now + self.cfg.poll_s, _LEASE, w.id, w.gen)
            return
        for r in batch:
            if r.state == "leased":
                self.reclaimed += 1
            if r.attempts:
                self.retried += 1
            r.state, r.owner, r.expires = "leased", w.id, self.now + self.cfg.lease_s
            r.attempts += 1
            r.compute = 0.0
        w.batch = batch
        w.step = 0
        w.renewed = self.now
        w.batch_start = self.now + self.cfg.prefill_s * len(batch)
        self.batches += 1
        self.push(w.batch_start + self.cfg.per_token_s, _STEP, w.id, w.gen)

    def renew(self, w: _Worker) -> None:
        """Renewals happen every lease_s / 3 from the thread; model them lazily."""
        interval = max(0.05, self.cfg.lease_s / 3)
        while w.renewed + interval <= self.now:
            w.renewed += interval
        for r in w.batch:
            if r.owner == w.id and r.state == "leased":
                r.expires = w.renewed + self.cfg.lease_s

    def on_step(self, w: _Worker) -> None:
        if w.exited is not None or not w.batch:
            return
        w.step += 1
        self.renew(w)
        active = [r for r in w.batch if r.state == "leased" and r.owner == w.id]
        share = self.cfg.per_token_s / max(1, len(active))
        still: list[_Req] = []
        for r in w.batch:
            if r.state != "leased" or r.owner != w.id:
                # lease lost to another worker (expired while we decoded); the result is late
                self.rejected_s += share
                continue
            r.compute += share
            if w.step >= r.length:
                r.state, r.owner = "done", None
                self.done += 1
                self.useful_s += r.compute + self.cfg.prefill_s
                self.last_commit = self.now + self.cfg.commit_s
            else:
                still.append(r)
        w.batch = still
        if w.soft_at is not None:
            # preemption notice: stop at this step boundary, release what is unfinished
            self.release(w)
            self.exit(w)
            return
        if still:
            self.push(self.now + self.cfg.per_token_s + self.cfg.commit_s, _STEP, w.id, w.gen)
        else:
            w.gen += 1
            self.try_lease(w)

    def release(self, w: _Worker) -> None:
        for r in w.batch:
            if r.state == "leased" and r.owner == w.id:
                r.state, r.owner = "pending", None
                self.released += 1
        w.batch = []

    def exit(self, w: _Worker) -> None:
        if w.exited is not None:
            return
        w.exited = self.now
        w.gen += 1
        if self.done < len(self.reqs):
            self.push(self.now + self.cfg.restart_delay_s + self.cfg.poll_s / 2, _SPAWN)

    # ---- kills ----------------------------------------------------------------------

    def on_kill(self) -> None:
        assert self.schedule is not None
        candidates = [w for w in self.alive()]
        if not candidates:
            self.schedule.next_at = self.now + self.cfg.poll_s
            self.push(self.schedule.next_at, _KILL)
            return
        victim_id, hard = self.schedule.draw(self.now, [str(w.id) for w in candidates])
        w = self.workers[int(victim_id)]
        if hard:
            self.kills_hard += 1
            # in-flight work is lost; leases expire from the last renewal
            self.renew(w)
            w.batch = []
            self.exit(w)
        else:
            self.kills_soft += 1
            w.stopping = True
            w.soft_at = self.now
            if not w.batch:
                self.exit(w)
            elif w.ready is not None and w.step == 0 and self.now < w.batch_start:
                # still prefilling: the stop check runs before the first step
                self.release(w)
                self.exit(w)
            # else: the pending step event ends the batch at the next boundary;
            # a batch step longer than grace_s is cut short by the hard kill below
            if w.exited is None:
                self.push(self.now + self.cfg.grace_s, _POLL, w.id, w.gen)
        if self.schedule.due(self.now):
            self.push(self.now, _KILL)
        elif self.schedule.next_at != float("inf"):
            self.push(self.schedule.next_at, _KILL)

    # ---- run ------------------------------------------------------------------------

    def run(self) -> SimResult:
        cfg = self.cfg
        for _ in range(cfg.workers):
            self.spawn()
        if self.schedule is not None and self.schedule.next_at != float("inf"):
            self.push(self.schedule.next_at, _KILL)
        timed_out = False
        while self.events:
            t, kind, _, wid, gen = heapq.heappop(self.events)
            if self.done >= len(self.reqs):
                # job finished: the coordinator sees it at its next poll and every worker
                # exits at its next lease attempt; nothing else happens
                break
            self.now = t
            if cfg.timeout_s is not None and t > cfg.timeout_s:
                timed_out = True
                break
            if kind == _SPAWN:
                self.spawn()
            elif kind == _KILL:
                self.on_kill()
            elif kind == _READY:
                self.on_ready(self.workers[wid])
            elif kind == _STEP:
                w = self.workers[wid]
                if w.gen == gen:
                    self.on_step(w)
            elif kind == _LEASE:
                w = self.workers[wid]
                if w.gen == gen:
                    self.try_lease(w)
            elif kind == _POLL:
                w = self.workers[wid]
                if w.exited is None and w.gen == gen:
                    w.batch = []
                    self.exit(w)
        end = self.now if timed_out else self.last_commit + cfg.poll_s / 2
        for w in self.workers.values():
            if w.exited is None:
                w.exited = end  # workers exit at their next lease attempt
        billed = sum((w.exited or end) - w.spawned for w in self.workers.values())
        startup = sum(
            ((w.ready if w.ready is not None else w.exited) or end) - w.spawned
            for w in self.workers.values()
        )
        wasted = billed - self.useful_s
        finished = self.done >= len(self.reqs)
        return SimResult(
            finished=finished,
            wall_s=end,
            done=self.done,
            total=len(self.reqs),
            billed_s=billed,
            useful_s=self.useful_s,
            startup_s=startup,
            rejected_s=self.rejected_s,
            wasted_s=wasted,
            wasted_fraction=wasted / billed if billed > 0 else 0.0,
            cost=billed / 3600.0 * cfg.price_per_gpu_hour,
            kills_soft=self.kills_soft,
            kills_hard=self.kills_hard,
            workers_total=len(self.workers),
            retried_results=self.retried,
            leases_reclaimed=self.reclaimed,
            leases_released=self.released,
            batches=self.batches,
        )


def simulate(cfg: SimConfig) -> SimResult:
    return Simulator(cfg).run()


def lengths_from_requests(requests: list, seed: int | None = None) -> list[int]:
    """Token lengths for a request list: ``max_tokens`` each (the upper bound a run pays for)."""
    return [r.max_tokens for r in requests]


def mean_lengths(count: int, mean_tokens: int) -> list[int]:
    return [max(1, mean_tokens)] * count


def format_sim(r: SimResult) -> str:
    lines = [
        f"{'finished' if r.finished else 'unfinished'}: {r.done}/{r.total} results in"
        f" {r.wall_s:.1f}s, {r.batches} batches",
        f"  workers   {r.workers_total} started, {r.kills_soft} soft / {r.kills_hard} hard kills",
        f"  gpu time  billed {r.billed_s:.1f}s, useful {r.useful_s:.1f}s, wasted {r.wasted_s:.1f}s"
        f" ({r.wasted_fraction * 100:.1f}%), of which startup {r.startup_s:.1f}s,"
        f" late results {r.rejected_s:.1f}s",
        f"  recovery  {r.leases_reclaimed} leases reclaimed, {r.leases_released} released,"
        f" {r.retried_results} results retried",
        f"  cost      ${r.cost:.4f}",
    ]
    return "\n".join(lines)


def sweep_mean_interval(
    cfg: SimConfig, intervals: list[float | None], seeds: int = 5
) -> list[dict]:
    """Average finish time, waste and cost over seeds for each mean interval between kills,
    for the platform and for the plain batch run that restarts from scratch."""
    rows = []
    for mean in intervals:
        runs = []
        base = []
        for seed in range(seeds):
            c = dataclasses.replace(cfg, trace=[])
            c.chaos = (
                None
                if mean is None
                else ChaosConfig(
                    mean_interval_s=mean,
                    hard_fraction=cfg.chaos.hard_fraction if cfg.chaos else 0.5,
                    seed=seed,
                )
            )
            runs.append(simulate(c))
            base.append(simulate_baseline(c))
            if mean is None:
                break
        n = len(runs)
        rows.append(
            {
                "mean_interval_s": mean,
                "runs": n,
                "wall_s": sum(r.wall_s for r in runs) / n,
                "wasted_fraction": sum(r.wasted_fraction for r in runs) / n,
                "cost": sum(r.cost for r in runs) / n,
                "kills": sum(r.kills_soft + r.kills_hard for r in runs) / n,
                "finished": all(r.finished for r in runs),
                "baseline_wall_s": sum(r.wall_s for r in base) / n,
                "baseline_wasted_fraction": sum(r.wasted_fraction for r in base) / n,
                "baseline_cost": sum(r.cost for r in base) / n,
                "baseline_finished": sum(1 for r in base if r.finished),
            }
        )
    return rows


def simulate_baseline(cfg: SimConfig) -> SimResult:
    """The plain batch run under the same kills: ``workers`` processes, each with its share
    of the file, results in memory, restart from zero after a kill.

    A process finishes on the first attempt that runs through without a
    kill. Kills come from the same chaos schedule (same seed) as
    ``simulate`` and hit a random running process.
    """
    schedule: ChaosSchedule | ChaosTrace | None = None
    if cfg.chaos:
        schedule = ChaosSchedule(cfg.chaos, 0.0)
    elif cfg.trace:
        schedule = ChaosTrace(cfg.trace, 0.0, seed=cfg.chaos_seed)
    n = len(cfg.lengths)
    batches = [cfg.lengths[i : i + cfg.batch_size] for i in range(0, n, cfg.batch_size)]
    lanes = max(1, min(cfg.workers, len(batches)))
    pass_s = [0.0] * lanes
    for i, b in enumerate(batches):
        pass_s[i % lanes] += cfg.prefill_s * len(b) + max(b) * cfg.per_token_s
    # per lane: start of the current attempt, its end, finished flag
    start = [0.0] * lanes
    end = [cfg.startup_s + p for p in pass_s]
    finished = [False] * lanes
    billed = 0.0
    attempts = lanes
    soft = hard = 0
    now = 0.0
    timed_out = False
    while not all(finished):
        running = [i for i in range(lanes) if not finished[i]]
        next_end = min(end[i] for i in running)
        kill_at = schedule.next_at if schedule is not None else float("inf")
        if cfg.timeout_s is not None and min(next_end, kill_at) > cfg.timeout_s:
            for i in running:
                billed += cfg.timeout_s - start[i]
            now = cfg.timeout_s
            timed_out = True
            break
        if next_end <= kill_at:
            now = next_end
            for i in running:
                if end[i] <= now:
                    finished[i] = True
                    billed += end[i] - start[i]
            continue
        assert schedule is not None
        now = kill_at
        victim, is_hard = schedule.draw(now, [str(i) for i in running])
        i = int(victim)
        if is_hard:
            hard += 1
        else:
            soft += 1
        billed += now - start[i]
        start[i] = now + cfg.restart_delay_s
        end[i] = start[i] + cfg.startup_s + pass_s[i]
        attempts += 1
    done_lanes = [i for i in range(lanes) if finished[i]]
    useful = sum(pass_s[i] for i in done_lanes)
    done = sum(len(batches[j]) for j in range(len(batches)) if finished[j % lanes])
    wasted = billed - useful
    return SimResult(
        finished=not timed_out and all(finished),
        wall_s=now,
        done=done,
        total=n,
        billed_s=billed,
        useful_s=useful,
        startup_s=cfg.startup_s * attempts,
        rejected_s=0.0,
        wasted_s=wasted,
        wasted_fraction=wasted / billed if billed > 0 else 0.0,
        cost=billed / 3600.0 * cfg.price_per_gpu_hour,
        kills_soft=soft,
        kills_hard=hard,
        workers_total=attempts,
        retried_results=0,
        leases_reclaimed=0,
        leases_released=0,
        batches=len(batches) * (attempts // lanes if lanes else 1),
    )
