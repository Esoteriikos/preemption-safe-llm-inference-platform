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

import random
from dataclasses import dataclass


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
