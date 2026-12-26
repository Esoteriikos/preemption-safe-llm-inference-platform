"""Job model and on-disk layout.

A job lives in one directory::

    <job>/
      job.json        metadata written once at submit time
      requests.jsonl  copy of the submitted requests, one per line
      state.sqlite    queue, leases, results, worker records (see store.py)
      results.jsonl   written by ``presafe results``, one line per request id

A request line is ``{"id": str, "prompt": str, "max_tokens": int, ...}``.
Any other keys are sampling parameters passed through to the backend
(``temperature``, ``top_p``, ``seed``, ``stop``). Ids must be unique.

A result line is ``{"id": str, "text": str, "tokens": int, "finish_reason": str,
"worker_id": str, "attempt": int, "compute_s": float}``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

JOB_FILE = "job.json"
REQUESTS_FILE = "requests.jsonl"
STATE_FILE = "state.sqlite"
RESULTS_FILE = "results.jsonl"

RESERVED_KEYS = {"id", "prompt", "max_tokens"}

DEFAULT_GROUP_BY = "prefix:64"


class JobError(Exception):
    """Bad input file or job directory."""


@dataclass(frozen=True, slots=True)
class Request:
    id: str
    prompt: str
    max_tokens: int
    params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_line(cls, line: str, lineno: int) -> Request:
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise JobError(f"line {lineno}: not valid JSON: {exc.msg}") from None
        if not isinstance(obj, dict):
            raise JobError(f"line {lineno}: expected an object")
        rid = obj.get("id")
        if not isinstance(rid, str) or not rid:
            raise JobError(f"line {lineno}: 'id' must be a non-empty string")
        prompt = obj.get("prompt")
        if not isinstance(prompt, str):
            raise JobError(f"line {lineno} ({rid}): 'prompt' must be a string")
        max_tokens = obj.get("max_tokens", 64)
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
            raise JobError(f"line {lineno} ({rid}): 'max_tokens' must be a positive integer")
        params = {k: v for k, v in obj.items() if k not in RESERVED_KEYS}
        return cls(id=rid, prompt=prompt, max_tokens=max_tokens, params=params)

    def to_line(self) -> str:
        obj: dict[str, Any] = {"id": self.id, "prompt": self.prompt, "max_tokens": self.max_tokens}
        obj.update(self.params)
        return json.dumps(obj, ensure_ascii=False)


@dataclass(frozen=True, slots=True)
class Result:
    id: str
    text: str
    tokens: int
    finish_reason: str  # "length" | "stop" | "eos"
    worker_id: str = ""
    attempt: int = 0
    compute_s: float = 0.0

    def to_line(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


def group_key(request: Request, group_by: str = DEFAULT_GROUP_BY) -> str:
    """The key that decides which requests are leased together on one worker.

    ``prefix:N``: the first N characters of the prompt, so requests that share
    a system prompt or few-shot header land on the same worker and hit its
    prefix cache. ``field:NAME``: the request's ``NAME`` parameter, for callers
    that know the grouping. ``none``: every request is its own group, which is
    plain file order.
    """
    kind, _, arg = group_by.partition(":")
    if kind == "none":
        return ""
    if kind == "prefix":
        n = int(arg or 64)
        if n < 1:
            raise JobError("prefix length must be positive")
        return request.prompt[:n]
    if kind == "field":
        if not arg:
            raise JobError("group-by field needs a name: field:NAME")
        value = request.params.get(arg)
        return "" if value is None else str(value)
    raise JobError(f"unknown group-by {group_by!r}; use prefix:N, field:NAME or none")


def read_requests(path: Path) -> list[Request]:
    """Parse a JSONL file. Raises JobError on the first bad line or duplicate id."""
    requests: list[Request] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            req = Request.from_line(line, lineno)
            if req.id in seen:
                raise JobError(f"line {lineno}: duplicate id {req.id!r}")
            seen.add(req.id)
            requests.append(req)
    if not requests:
        raise JobError(f"{path}: no requests")
    return requests


def write_jsonl(path: Path, lines: Iterable[str]) -> int:
    """Write lines to a temporary file then rename, so readers never see a partial file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    n = 0
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        for line in lines:
            fh.write(line)
            fh.write("\n")
            n += 1
    tmp.replace(path)
    return n


def iter_results(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        for raw in fh:
            if raw.strip():
                yield json.loads(raw)


@dataclass(slots=True)
class JobDir:
    """Paths inside a job directory and the metadata file."""

    root: Path

    @property
    def job_file(self) -> Path:
        return self.root / JOB_FILE

    @property
    def requests_file(self) -> Path:
        return self.root / REQUESTS_FILE

    @property
    def state_file(self) -> Path:
        return self.root / STATE_FILE

    @property
    def results_file(self) -> Path:
        return self.root / RESULTS_FILE

    def exists(self) -> bool:
        return self.job_file.exists() and self.state_file.exists()

    def read_meta(self) -> dict[str, Any]:
        if not self.job_file.exists():
            raise JobError(f"{self.root}: not a job directory (no {JOB_FILE})")
        return json.loads(self.job_file.read_text(encoding="utf-8"))

    def write_meta(self, meta: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.job_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(self.job_file)


def new_meta(
    name: str,
    source: Path,
    requests: list[Request],
    group_by: str = DEFAULT_GROUP_BY,
    owner: str = "",
    weight: float = 1.0,
    budget_usd: float | None = None,
) -> dict[str, Any]:
    if weight <= 0:
        raise JobError("weight must be positive")
    if budget_usd is not None and budget_usd < 0:
        raise JobError("budget must not be negative")
    total_tokens = sum(r.max_tokens for r in requests)
    return {
        "name": name,
        "created_at": time.time(),
        "source": str(source),
        "request_count": len(requests),
        "max_tokens_total": total_tokens,
        "group_by": group_by,
        "groups": len({group_key(r, group_by) for r in requests}),
        "owner": owner,
        "weight": weight,
        "budget_usd": budget_usd,
        "format": 3,
    }
