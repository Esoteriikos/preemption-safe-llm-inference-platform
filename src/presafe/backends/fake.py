"""Deterministic fake backend: no model, configurable time per decode step.

It imitates how a GPU decodes a batch: every step produces one token for
every active sequence and takes ``per_token_s`` wall time regardless of
how many sequences are active. So a bigger batch gives more throughput, and
losing a batch to a kill loses more work. Output text is a hash-driven
sequence of words, the same for the same (seed, prompt, max_tokens), which
is what lets the chaos test compare against a chaos-off run.

About half the requests stop early with an ``eos`` finish, so batches have
mixed lengths like a real workload.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Iterator

from ..job import Request, Result
from .base import Backend, BackendConfig, StopCheck

WORDS = (
    "the of and to in is was for on that with as by at from this be are or an "
    "it not were which have had has their one all but more when who will no "
    "if out so up its about into than them can only other new some could time "
    "these two may then do first any my now such like our over man me even most "
    "made after also did many before must through back years where much your "
    "way well down should because each just those people how too little state "
    "good very make world still own see men work long get here between both "
    "life being under never day same another know while last might us great old "
    "year off come since against go came right used take three"
).split()


def _digest(seed: int, prompt: str) -> bytes:
    return hashlib.sha256(f"{seed}\x00{prompt}".encode()).digest()


def planned_length(seed: int, request: Request) -> int:
    """How many tokens this request will produce: max_tokens or an earlier eos."""
    d = _digest(seed, request.prompt)
    span = 2 * request.max_tokens
    n = 1 + int.from_bytes(d[:4], "big") % span
    return min(n, request.max_tokens)


def token_at(seed: int, request: Request, i: int) -> str:
    d = hashlib.sha256(_digest(seed, request.prompt) + i.to_bytes(4, "big")).digest()
    return WORDS[int.from_bytes(d[:2], "big") % len(WORDS)]


def expected_result(seed: int, request: Request) -> Result:
    """The result the fake backend will produce, computed without running it."""
    n = planned_length(seed, request)
    text = " ".join(token_at(seed, request, i) for i in range(n))
    reason = "length" if n == request.max_tokens else "eos"
    return Result(id=request.id, text=text, tokens=n, finish_reason=reason)


class FakeBackend(Backend):
    name = "fake"

    def __init__(self, config: BackendConfig) -> None:
        super().__init__(config)
        self.per_token_s = float(config.per_token_s)
        self.startup_s = float(config.startup_s)
        self.seed = int(config.seed)

    def load(self) -> None:
        if self.startup_s > 0:
            time.sleep(self.startup_s)

    def generate(self, requests: list[Request], should_stop: StopCheck) -> Iterator[Result]:
        plan = {r.id: planned_length(self.seed, r) for r in requests}
        produced = {r.id: 0 for r in requests}
        compute = {r.id: 0.0 for r in requests}
        active = list(requests)
        while active:
            if should_stop():
                return
            t0 = time.perf_counter()
            if self.per_token_s > 0:
                time.sleep(self.per_token_s)
            step_s = time.perf_counter() - t0
            share = step_s / len(active)
            still = []
            for r in active:
                produced[r.id] += 1
                compute[r.id] += share
                if produced[r.id] >= plan[r.id]:
                    n = produced[r.id]
                    yield Result(
                        id=r.id,
                        text=" ".join(token_at(self.seed, r, i) for i in range(n)),
                        tokens=n,
                        finish_reason="length" if n == r.max_tokens else "eos",
                        compute_s=compute[r.id],
                    )
                else:
                    still.append(r)
            active = still
