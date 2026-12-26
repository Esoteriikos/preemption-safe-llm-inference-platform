"""Test double for the backend interface: deterministic tokens, a fixed wall time per
decode step for the whole batch, and a configurable load time.

Every step produces one token for every active sequence and takes
``per_token_s`` regardless of how many sequences are active, which is the
shape a GPU decode step has: a bigger batch gives more throughput and
loses more work when killed. Output text is hash-driven, the same for the
same (seed, prompt, max_tokens), so a chaos run can be compared with an
undisturbed run byte for byte. About half the requests stop early with an
``eos`` finish so batches have mixed lengths.

Options (``BackendConfig.extra``): ``per_token_s`` (default 0.01),
``startup_s`` (default 0), ``seed`` (default 0).

Failure injection: ``crash_at_batch=N`` ends the process abruptly
(``os._exit(3)``) when its N-th batch starts, the shape of a worker crash;
``stall_once_file=PATH`` makes the first worker to create PATH sleep
``stall_s`` (default 5) in its first batch while ignoring the stop check,
the shape of a hung engine whose leases must expire.

Prefix cache: ``prefill_block_s`` (default 0) is the time to prefill one
block of ``prefill_block_chars`` (default 64) prompt characters that is not
in this worker's cache; the cache holds ``prefill_cache_blocks`` (default
64) blocks with LRU eviction, keyed by the prompt prefix up to the block,
which is how an engine's prefix cache behaves.
"""

from __future__ import annotations

import hashlib
import os
import time
from collections import OrderedDict
from collections.abc import Iterator

from presafe.backends.base import Backend, BackendConfig, StopCheck
from presafe.job import Request, Result

DOUBLE = "tests.double:StepBackend"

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


def double_config(
    per_token_s: float = 0.0, startup_s: float = 0.0, seed: int = 0, **extra: object
) -> BackendConfig:
    return BackendConfig(
        name=DOUBLE,
        extra={"per_token_s": per_token_s, "startup_s": startup_s, "seed": seed, **extra},
    )


def _digest(seed: int, prompt: str) -> bytes:
    return hashlib.sha256(f"{seed}\x00{prompt}".encode()).digest()


def planned_length(seed: int, request: Request) -> int:
    """How many tokens this request will produce: max_tokens or an earlier eos."""
    d = _digest(seed, request.prompt)
    n = 1 + int.from_bytes(d[:4], "big") % (2 * request.max_tokens)
    return min(n, request.max_tokens)


def token_at(seed: int, request: Request, i: int) -> str:
    d = hashlib.sha256(_digest(seed, request.prompt) + i.to_bytes(4, "big")).digest()
    return WORDS[int.from_bytes(d[:2], "big") % len(WORDS)]


def expected_result(seed: int, request: Request) -> Result:
    """The result the double will produce, computed without running it."""
    n = planned_length(seed, request)
    text = " ".join(token_at(seed, request, i) for i in range(n))
    reason = "length" if n == request.max_tokens else "eos"
    return Result(id=request.id, text=text, tokens=n, finish_reason=reason)


class StepBackend(Backend):
    name = "step-double"

    def __init__(self, config: BackendConfig) -> None:
        super().__init__(config)
        self.per_token_s = config.opt("per_token_s", 0.01)
        self.startup_s = config.opt("startup_s", 0.0)
        self.seed = config.opt("seed", 0)
        self.prefill_block_s = config.opt("prefill_block_s", 0.0)
        self.block_chars = config.opt("prefill_block_chars", 64)
        self.cache_blocks = config.opt("prefill_cache_blocks", 64)
        self.crash_at_batch = config.opt("crash_at_batch", 0)
        self.stall_once_file = str(config.extra.get("stall_once_file") or "")
        self.stall_s = config.opt("stall_s", 5.0)
        self.batches = 0
        self.cache: OrderedDict[str, None] = OrderedDict()
        self.cache_hits = 0
        self.cache_misses = 0

    def _prefill_misses(self, prompt: str) -> int:
        """Blocks of this prompt not in the cache; inserts them (LRU) and returns the count."""
        misses = 0
        for end in range(self.block_chars, len(prompt) + 1, self.block_chars):
            key = hashlib.sha1(prompt[:end].encode()).hexdigest()
            if key in self.cache:
                self.cache.move_to_end(key)
                self.cache_hits += 1
            else:
                misses += 1
                self.cache_misses += 1
                self.cache[key] = None
                if len(self.cache) > self.cache_blocks:
                    self.cache.popitem(last=False)
        return misses

    def load(self) -> None:
        if self.startup_s > 0:
            time.sleep(self.startup_s)

    def _stall(self) -> None:
        """Exactly one worker across processes wins the marker file and hangs."""
        if not self.stall_once_file:
            return
        try:
            fd = os.open(self.stall_once_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return
        os.close(fd)
        time.sleep(self.stall_s)

    def generate(self, requests: list[Request], should_stop: StopCheck) -> Iterator[Result]:
        self.batches += 1
        if self.crash_at_batch and self.batches == self.crash_at_batch:
            os._exit(3)
        if self.batches == 1:
            self._stall()
        plan = {r.id: planned_length(self.seed, r) for r in requests}
        produced = {r.id: 0 for r in requests}
        compute = {r.id: 0.0 for r in requests}
        if self.prefill_block_s > 0:
            misses = {r.id: self._prefill_misses(r.prompt) for r in requests}
            t0 = time.perf_counter()
            time.sleep(self.prefill_block_s * sum(misses.values()))
            spent = time.perf_counter() - t0
            total = sum(misses.values()) or 1
            for r in requests:
                compute[r.id] += spent * misses[r.id] / total
        active = list(requests)
        while active:
            if should_stop():
                return
            t0 = time.perf_counter()
            if self.per_token_s > 0:
                time.sleep(self.per_token_s)
            share = (time.perf_counter() - t0) / len(active)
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
