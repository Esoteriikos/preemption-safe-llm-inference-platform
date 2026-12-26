"""Worker pools and the deadline-aware planner.

A pool is a kind of GPU to run workers on: a price per GPU-hour, backend
options (a model path, a vLLM server URL, tensor parallel size), how many
workers it may hold, and how often its workers get taken away. A run can
mix pools, for example a cheap spot pool that is preempted often and an
on-demand pool that is not.

The planner answers: given the requests left, a deadline, and for each
pool its measured throughput per worker and its measured share of wasted
time, how many workers of each pool finish by the deadline at the lowest
cost? Cost is ``sum(n_i * price_i) * finish_time`` and finish time is
``remaining / sum(n_i * effective_rate_i)``, so the cheapest plan uses the
pool with the lowest price per effective request as far as its capacity
and the deadline allow, and adds faster pools only as needed. Pool counts
are small integers, so the planner tries every combination.

Pool spec syntax (``--pool``)::

    NAME:workers=4,price=0.9,max_workers=8,chaos_mean_s=600,rate=0.8,waste=0.2,
         model=...,backend=vllm-server,opt.url=http://spot-1:8000/v1

``rate`` (requests per worker-second) and ``waste`` (0..1) are priors used
until the pool has produced enough results to be measured.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field, replace
from typing import Any

from .backends.base import BackendConfig
from .chaos import ChaosConfig


class PoolError(ValueError):
    pass


@dataclass(slots=True)
class PoolConfig:
    name: str
    workers: int = 1
    max_workers: int | None = None
    price_per_gpu_hour: float = 2.0
    backend: BackendConfig = field(default_factory=BackendConfig)
    chaos: ChaosConfig | None = None
    rate_prior: float | None = None  # requests per worker-second
    waste_prior: float = 0.0  # share of billed time that produces nothing
    startup_prior_s: float = 0.0  # seconds from process start to model loaded

    def __post_init__(self) -> None:
        if self.workers < 0:
            raise PoolError(f"pool {self.name}: workers must be >= 0")
        if self.max_workers is None:
            self.max_workers = max(self.workers, 1)
        if self.max_workers < self.workers:
            raise PoolError(f"pool {self.name}: max_workers below workers")
        if self.price_per_gpu_hour < 0:
            raise PoolError(f"pool {self.name}: price must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "name": self.name,
            "workers": self.workers,
            "max_workers": self.max_workers,
            "price_per_gpu_hour": self.price_per_gpu_hour,
            "backend": self.backend.name,
            "model": self.backend.model,
            "backend_opts": dict(self.backend.extra),
            "rate_prior": self.rate_prior,
            "waste_prior": self.waste_prior,
            "startup_prior_s": self.startup_prior_s,
        }
        if self.chaos:
            d["chaos"] = {
                "mean_interval_s": self.chaos.mean_interval_s,
                "hard_fraction": self.chaos.hard_fraction,
                "seed": self.chaos.seed,
            }
        return d


def parse_pool_spec(
    spec: str, base: BackendConfig, default_price: float, chaos_seed: int = 0
) -> PoolConfig:
    """Parse ``NAME:key=value,...``; keys not given come from the run's defaults."""
    name, sep, rest = spec.partition(":")
    name = name.strip()
    if not name:
        raise PoolError(f"pool spec {spec!r} has no name")
    kv: dict[str, str] = {}
    if sep and rest.strip():
        for part in rest.split(","):
            if "=" not in part:
                raise PoolError(f"pool {name}: expected key=value, got {part!r}")
            k, v = part.split("=", 1)
            kv[k.strip()] = v.strip()
    extra = dict(base.extra)
    for k in list(kv):
        if k.startswith("opt."):
            extra[k[4:]] = kv.pop(k)
    backend = replace(
        base,
        name=kv.pop("backend", base.name),
        model=kv.pop("model", base.model),
        extra=extra,
    )
    chaos = None
    if "chaos_mean_s" in kv:
        chaos = ChaosConfig(
            mean_interval_s=float(kv.pop("chaos_mean_s")),
            hard_fraction=float(kv.pop("chaos_hard_fraction", "0.5")),
            seed=int(kv.pop("chaos_seed", str(chaos_seed))),
        )
    try:
        workers = int(kv.pop("workers", "1"))
        max_workers = int(kv["max_workers"]) if "max_workers" in kv else None
        kv.pop("max_workers", None)
        price = float(kv.pop("price", str(default_price)))
        rate = float(kv["rate"]) if "rate" in kv else None
        kv.pop("rate", None)
        waste = float(kv.pop("waste", "0"))
        startup = float(kv.pop("startup", "0"))
    except ValueError as exc:
        raise PoolError(f"pool {name}: {exc}") from None
    if kv:
        raise PoolError(f"pool {name}: unknown keys {sorted(kv)}")
    return PoolConfig(
        name=name,
        workers=workers,
        max_workers=max_workers,
        price_per_gpu_hour=price,
        backend=backend,
        chaos=chaos,
        rate_prior=rate,
        waste_prior=waste,
        startup_prior_s=startup,
    )


# ---- planner ----------------------------------------------------------------------


@dataclass(slots=True)
class PoolEstimate:
    """What the planner knows about a pool right now."""

    name: str
    price_per_gpu_hour: float
    max_workers: int
    rate: float  # accepted results per worker-second while alive
    waste: float  # share of billed time that produced nothing, 0..1
    min_workers: int = 0
    startup_s: float = 0.0  # billed before a new worker produces anything
    current: int = 0  # workers already running: their startup is sunk

    @property
    def effective_rate(self) -> float:
        # ``rate`` is measured on billed time, so waste is already in it when measured;
        # for a prior the caller passes the pool's expected rate and waste separately.
        return max(0.0, self.rate * (1.0 - self.waste))

    @property
    def price_per_request(self) -> float:
        if self.effective_rate <= 0:
            return float("inf")
        return self.price_per_gpu_hour / 3600.0 / self.effective_rate


@dataclass(slots=True)
class Plan:
    counts: dict[str, int]
    finish_s: float | None  # expected seconds to finish; None if no capacity
    cost: float  # expected cost of the remaining work
    deadline_s: float | None
    deadline_met: bool
    remaining: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "counts": dict(self.counts),
            "finish_s": self.finish_s,
            "cost": self.cost,
            "deadline_s": self.deadline_s,
            "deadline_met": self.deadline_met,
            "remaining": self.remaining,
        }


def plan(remaining: int, deadline_s: float | None, pools: list[PoolEstimate]) -> Plan:
    """Lowest-cost worker counts that finish ``remaining`` requests by ``deadline_s``.

    Cost counts the startup of every worker that would have to be added
    (running ones have paid it), so with equal price per request fewer
    workers are cheaper and a plan does not flip pools for a small gain;
    among equal costs fewer workers win, then the earlier finish. Without a
    deadline the answer is the cheapest pool alone. If no combination meets
    the deadline, the plan is the one that finishes soonest, flagged
    ``deadline_met=False``.
    """
    if remaining <= 0:
        return Plan({p.name: 0 for p in pools}, 0.0, 0.0, deadline_s, True, 0)
    usable = [p for p in pools if p.effective_rate > 0 and p.max_workers > 0]
    if not usable:
        return Plan({p.name: p.min_workers for p in pools}, None, 0.0, deadline_s, False, remaining)

    best_ok: tuple[tuple[float, int, float], float, float, dict[str, int]] | None = None
    best_any: tuple[tuple[float, float], float, float, dict[str, int]] | None = None
    ranges = [range(p.min_workers, p.max_workers + 1) for p in usable]
    for combo in itertools.product(*ranges):
        capacity = sum(n * p.effective_rate for n, p in zip(combo, usable, strict=True))
        if capacity <= 0:
            continue
        finish = remaining / capacity
        cost = sum(
            p.price_per_gpu_hour / 3600.0 * (n * finish + p.startup_s * max(0, n - p.current))
            for n, p in zip(combo, usable, strict=True)
        )
        counts = {p.name: n for n, p in zip(combo, usable, strict=True)}
        total = sum(combo)
        if best_any is None or (finish, cost) < best_any[0]:
            best_any = ((finish, cost), finish, cost, counts)
        if deadline_s is None or finish <= deadline_s:
            key = (cost, total, finish)
            if best_ok is None or key < best_ok[0]:
                best_ok = (key, finish, cost, counts)
    base = {p.name: p.min_workers for p in pools}
    if best_ok is not None:
        _, finish, cost, counts = best_ok
        return Plan({**base, **counts}, finish, cost, deadline_s, True, remaining)
    assert best_any is not None
    _, finish, cost, counts = best_any
    return Plan({**base, **counts}, finish, cost, deadline_s, False, remaining)


def format_plan(p: Plan, pools: list[PoolEstimate]) -> str:
    by_name = {e.name: e for e in pools}
    lines = [f"plan for {p.remaining} remaining requests"]
    for name, n in p.counts.items():
        e = by_name.get(name)
        detail = ""
        if e is not None:
            detail = (
                f"  ${e.price_per_gpu_hour:.2f}/h, {e.effective_rate:.3f} req/s each,"
                f" ${1000 * e.price_per_request:.3f} per 1000 requests"
            )
        lines.append(f"  {name:<12} {n:>3} worker(s){detail}")
    if p.finish_s is None:
        lines.append("  no pool has throughput yet; keeping the current counts")
    else:
        met = (
            ""
            if p.deadline_s is None
            else (" (meets deadline)" if p.deadline_met else " (MISSES deadline)")
        )
        lines.append(f"  expected finish in {p.finish_s:.0f}s{met}, expected cost ${p.cost:.4f}")
    return "\n".join(lines)
