"""The backend interface every generation engine implements.

A backend turns a batch of requests into results. It yields each result as
soon as that sequence finishes, so the worker can commit it at once, and it
checks ``should_stop()`` between decode steps so a preemption notice ends
the batch quickly. Sequences still unfinished when it stops are simply not
yielded; the worker releases their leases.

``compute_s`` on each result is the share of backend wall time spent on that
sequence: for a step-wise backend the step's duration divided by the
sequences active in it. The status view adds these up as useful work and
compares the sum with total worker lifetime to get wasted work.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

from ..job import Request, Result

StopCheck = Callable[[], bool]


@dataclass(slots=True)
class BackendConfig:
    name: str = "fake"
    model: str | None = None
    per_token_s: float = 0.01  # fake: wall time per decode step (whole batch)
    startup_s: float = 0.0  # fake: simulated model load time
    device: str = "cpu"  # hf: torch device
    seed: int = 0  # fake: makes outputs deterministic per (seed, prompt)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_args(self) -> list[str]:
        args = ["--backend", self.name, "--per-token-s", str(self.per_token_s)]
        args += ["--startup-s", str(self.startup_s), "--device", self.device]
        args += ["--seed", str(self.seed)]
        if self.model:
            args += ["--model", self.model]
        for k, v in self.extra.items():
            args += ["--backend-opt", f"{k}={v}"]
        return args


class Backend(ABC):
    name: str = "base"

    def __init__(self, config: BackendConfig) -> None:
        self.config = config

    @abstractmethod
    def load(self) -> None:
        """Load the model. Called once per worker process; its time counts as startup cost."""

    @abstractmethod
    def generate(self, requests: list[Request], should_stop: StopCheck) -> Iterator[Result]:
        """Yield one Result per finished request, in completion order."""

    def close(self) -> None:
        return None


def attribute_compute(
    requests: list[Request], tokens: dict[str, int], wall_s: float
) -> dict[str, float]:
    """Split a batch's wall time across requests in proportion to tokens generated.

    Used by backends that run a whole batch in one opaque call.
    """
    total = sum(tokens.get(r.id, 0) for r in requests) or 1
    return {r.id: wall_s * tokens.get(r.id, 0) / total for r in requests}


def make_backend(config: BackendConfig) -> Backend:
    if config.name == "fake":
        from .fake import FakeBackend

        return FakeBackend(config)
    if config.name == "transformers":
        from .hf import TransformersBackend

        return TransformersBackend(config)
    if config.name == "vllm":
        from .vllm_backend import VllmBackend

        return VllmBackend(config)
    raise ValueError(f"unknown backend {config.name!r}; choose fake, transformers or vllm")


def never_stop() -> bool:
    return False


class Clock:
    """Monotonic wall clock, separated so tests can read elapsed time without sleeping."""

    @staticmethod
    def now() -> float:
        return time.perf_counter()
