"""The backend interface every generation engine implements.

A backend turns a batch of requests into results. It yields each result as
soon as that sequence finishes, so the worker can commit it at once, and it
checks ``should_stop()`` between decode steps where the engine allows, so a
preemption notice ends the batch quickly. Sequences still unfinished when
it stops are simply not yielded; the worker releases their leases.

``compute_s`` on each result is the share of backend wall time spent on that
sequence. The status view adds these up as useful work and compares the sum
with total worker lifetime to get wasted work.

Backends: ``vllm`` (in-process ``vllm.LLM``) and ``vllm-server`` (an
OpenAI-compatible vLLM server over HTTP). ``make_backend`` also accepts a
``module:Class`` path so a deployment can plug in its own engine.
"""

from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

from ..job import Request, Result

StopCheck = Callable[[], bool]


@dataclass(slots=True)
class BackendConfig:
    name: str = "vllm"
    model: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_args(self) -> list[str]:
        args = ["--backend", self.name]
        if self.model:
            args += ["--model", self.model]
        for k, v in self.extra.items():
            args += ["--backend-opt", f"{k}={v}"]
        return args

    def opt(self, key: str, default: Any) -> Any:
        """An ``extra`` value cast to the default's type (CLI values arrive as strings)."""
        value = self.extra.get(key, default)
        if isinstance(default, bool):
            return value if isinstance(value, bool) else str(value).lower() in ("1", "true", "yes")
        if isinstance(default, int | float) and not isinstance(value, int | float):
            return type(default)(value)
        return value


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
    if config.name == "vllm":
        from .vllm_backend import VllmBackend

        return VllmBackend(config)
    if config.name == "vllm-server":
        from .vllm_server import VllmServerBackend

        return VllmServerBackend(config)
    if ":" in config.name:
        module_name, _, class_name = config.name.partition(":")
        try:
            cls = getattr(importlib.import_module(module_name), class_name)
        except (ImportError, AttributeError) as exc:
            raise ValueError(f"cannot import backend {config.name!r}: {exc}") from None
        if not (isinstance(cls, type) and issubclass(cls, Backend)):
            raise ValueError(f"{config.name!r} is not a Backend subclass")
        return cls(config)
    raise ValueError(f"unknown backend {config.name!r}; choose vllm or vllm-server")


def never_stop() -> bool:
    return False
