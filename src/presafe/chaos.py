"""Fault injection: kill random workers on a schedule.

Kills arrive as a Poisson process with mean ``mean_interval_s`` between
them (so the interruption rate is ``1 / mean_interval_s`` per second
across the whole fleet, not per worker). Each kill is hard with probability
``hard_fraction``: a hard kill is ``TerminateProcess`` / ``SIGKILL``, the
worker gets no chance to do anything; a soft kill is the preemption notice
(``SIGTERM``, or ``CTRL_BREAK`` on Windows) followed by a hard kill after
``grace_s`` if the worker is still alive, which is how cloud providers
reclaim a spot instance. The schedule is reproducible from ``seed``.
"""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class ChaosConfig:
    mean_interval_s: float
    hard_fraction: float = 0.5
    seed: int = 0
    min_interval_s: float = 0.0
    max_kills: int | None = None  # stop injecting after this many kills

    def __post_init__(self) -> None:
        if self.mean_interval_s <= 0:
            raise ValueError("chaos mean interval must be positive")
        if not 0.0 <= self.hard_fraction <= 1.0:
            raise ValueError("hard fraction must be between 0 and 1")


class ChaosSchedule:
    """Draws kill times and kinds. ``next_at`` is the absolute time of the next kill."""

    def __init__(self, config: ChaosConfig, start: float) -> None:
        self.config = config
        self.rng = random.Random(config.seed)
        self.kills = 0
        self.next_at = start + self._gap()

    def _gap(self) -> float:
        return max(
            self.config.min_interval_s, self.rng.expovariate(1.0 / self.config.mean_interval_s)
        )

    def due(self, now: float) -> bool:
        if self.config.max_kills is not None and self.kills >= self.config.max_kills:
            return False
        return now >= self.next_at

    def draw(self, now: float, candidates: list[str]) -> tuple[str, bool]:
        """Pick the worker to kill and whether the kill is hard; advance the schedule."""
        victim = self.rng.choice(candidates)
        hard = self.rng.random() < self.config.hard_fraction
        self.kills += 1
        self.next_at = now + self._gap()
        return victim, hard


# ---- recorded traces ------------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class TraceKill:
    """One kill from a trace: seconds after the run started, hard or soft, optional pool."""

    t_s: float
    hard: bool
    pool: str | None = None


def read_trace(path: str | Path) -> list[TraceKill]:
    """A kill trace: CSV with header ``t_s,kind[,pool]``; ``kind`` is ``hard`` or ``soft``.

    Lines starting with ``#`` are ignored. Kills are sorted by time.
    """
    kills: list[TraceKill] = []
    with Path(path).open(encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.reader(fh) if r and not r[0].lstrip().startswith("#")]
    if not rows:
        return kills
    header = [c.strip().lower() for c in rows[0]]
    if "t_s" not in header or "kind" not in header:
        raise ValueError(f"{path}: the trace needs a header with t_s and kind")
    ti, ki = header.index("t_s"), header.index("kind")
    pi = header.index("pool") if "pool" in header else None
    for n, row in enumerate(rows[1:], start=2):
        try:
            t = float(row[ti])
        except (ValueError, IndexError):
            raise ValueError(f"{path}:{n}: bad t_s in {row!r}") from None
        kind = row[ki].strip().lower() if ki < len(row) else ""
        if kind not in ("hard", "soft"):
            raise ValueError(f"{path}:{n}: kind must be hard or soft, got {kind!r}")
        pool = row[pi].strip() or None if pi is not None and pi < len(row) else None
        kills.append(TraceKill(t, kind == "hard", pool))
    kills.sort(key=lambda k: k.t_s)
    return kills


def write_trace(path: str | Path, kills: list[TraceKill]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["t_s", "kind", "pool"])
        for k in kills:
            w.writerow([f"{k.t_s:.3f}", "hard" if k.hard else "soft", k.pool or ""])


class ChaosTrace:
    """Replays recorded kills. Same interface as ChaosSchedule, victims still random."""

    def __init__(self, kills: list[TraceKill], start: float, seed: int = 0) -> None:
        self.pending = sorted(kills, key=lambda k: k.t_s)
        self.start = start
        self.rng = random.Random(seed)
        self.kills = 0

    @property
    def next_at(self) -> float:
        return self.start + self.pending[0].t_s if self.pending else float("inf")

    @next_at.setter
    def next_at(self, value: float) -> None:  # the coordinator postpones a kill with no victim
        if self.pending:
            k = self.pending[0]
            self.pending[0] = TraceKill(value - self.start, k.hard, k.pool)

    def due(self, now: float) -> bool:
        return bool(self.pending) and now >= self.next_at

    def pool(self) -> str | None:
        return self.pending[0].pool if self.pending else None

    def draw(self, now: float, candidates: list[str]) -> tuple[str, bool]:
        k = self.pending.pop(0)
        self.kills += 1
        return self.rng.choice(candidates), k.hard
