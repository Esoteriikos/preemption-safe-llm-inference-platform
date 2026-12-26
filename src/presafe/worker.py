"""Worker process: lease a batch, run the backend, commit results, repeat.

Shutdown paths:

* ``finished``: no pending or reclaimable requests remain and every request
  is done. The worker exits by itself.
* ``stopped``: a preemption notice arrived (SIGTERM, SIGINT, SIGBREAK on
  Windows, or the coordinator set ``stop_requested`` in the state file).
  The backend stops at the next decode step, finished sequences are
  committed, unfinished leases are released at once, and the process exits.
* a hard kill: nothing runs. The leases expire and another worker reclaims
  them; the coordinator records the exit.

A renewal thread extends the current leases every ``lease_s / 3`` seconds
and doubles as the heartbeat, so a worker stuck in a long decode step keeps
its leases while a dead one loses them within one lease period.
"""

from __future__ import annotations

import os
import signal
import sys
import threading
import time
import uuid
from pathlib import Path

from .backends.base import BackendConfig, make_backend
from .job import JobDir
from .store import Lease, Store


def new_worker_id() -> str:
    return f"w-{uuid.uuid4().hex[:8]}"


class Worker:
    def __init__(
        self,
        job: Path,
        backend: BackendConfig,
        *,
        batch_size: int = 16,
        lease_s: float = 30.0,
        worker_id: str | None = None,
        poll_s: float = 0.5,
        quiet: bool = False,
        pool: str = "default",
        price: float | None = None,
        max_batch_s: float | None = None,
    ) -> None:
        self.job = JobDir(job)
        self.backend_config = backend
        self.batch_size = max(1, batch_size)
        self.lease_s = lease_s
        # a batch that runs longer than this stops being renewed: a hung engine must not
        # hold its requests forever. Default 20 leases.
        self.max_batch_s = max_batch_s if max_batch_s is not None else 20.0 * lease_s
        self.batch_started = 0.0
        self.worker_id = worker_id or new_worker_id()
        self.poll_s = poll_s
        self.quiet = quiet
        self.pool = pool
        self.price = price
        self.stop = threading.Event()
        self._lock = threading.Lock()
        self._current: list[Lease] = []
        self.prefer_group: str | None = None
        self.exit_reason = "error"
        self.batches = 0
        self.committed = 0
        self.rejected = 0

    def log(self, msg: str) -> None:
        if not self.quiet:
            print(f"[{self.worker_id}] {msg}", file=sys.stderr, flush=True)

    # ---- signals ------------------------------------------------------------------

    def request_stop(self, why: str = "signal") -> None:
        if not self.stop.is_set():
            self.log(f"stop requested ({why})")
            self.stop.set()

    def install_signal_handlers(self) -> None:
        def handler(signum, frame):  # noqa: ARG001
            self.request_stop(f"signal {signum}")

        for name in ("SIGTERM", "SIGINT", "SIGBREAK"):
            sig = getattr(signal, name, None)
            if sig is not None:
                try:
                    signal.signal(sig, handler)
                except (ValueError, OSError):
                    pass  # not the main thread

    # ---- renewal thread -----------------------------------------------------------

    def _renewal_loop(self) -> None:
        interval = max(0.05, self.lease_s / 3)
        with Store(self.job.state_file) as store:
            while not self.stop.wait(interval):
                with self._lock:
                    leases = list(self._current)
                    held = time.time() - self.batch_started if leases else 0.0
                if leases and held > self.max_batch_s:
                    self.log(
                        f"batch running for {held:.0f}s (> {self.max_batch_s:.0f}s);"
                        " leaving its leases to expire"
                    )
                    leases = []
                try:
                    if leases:
                        renewed = store.renew(self.worker_id, leases, self.lease_s)
                        with self._lock:
                            # only leases still in flight count as lost; the main thread
                            # may have completed some between the snapshot and the renewal
                            lost = [
                                lease.request.id
                                for lease in self._current
                                if lease in leases and lease.request.id not in renewed
                            ]
                        if lost:
                            self.log(f"lost {len(lost)} lease(s) while renewing: {lost}")
                    if store.heartbeat(self.worker_id):
                        self.request_stop("coordinator")
                except Exception as exc:  # keep renewing; a transient lock is not fatal
                    self.log(f"renewal error: {exc!r}")

    # ---- main loop ----------------------------------------------------------------

    def run(self) -> str:
        store = Store(self.job.state_file)
        store.worker_started(
            self.worker_id, os.getpid(), self.backend_config.name, pool=self.pool, price=self.price
        )
        backend = make_backend(self.backend_config)
        renewer = threading.Thread(target=self._renewal_loop, name="lease-renewal", daemon=True)
        try:
            backend.load()
            store.worker_ready(self.worker_id)
            renewer.start()
            self.log(
                f"ready (backend={backend.name}, batch={self.batch_size}, lease={self.lease_s}s)"
            )
            while not self.stop.is_set():
                leases = store.lease(
                    self.worker_id, self.batch_size, self.lease_s, prefer_group=self.prefer_group
                )
                if not leases:
                    if store.counts().finished:
                        self.exit_reason = "finished"
                        break
                    self.stop.wait(self.poll_s)
                    continue
                self.batches += 1
                groups = [lease.group for lease in leases]
                self.prefer_group = max(set(groups), key=groups.count)
                with self._lock:
                    self._current = list(leases)
                    self.batch_started = time.time()
                by_id = {lease.request.id: lease for lease in leases}
                for result in backend.generate(
                    [lease.request for lease in leases], self.stop.is_set
                ):
                    lease = by_id.pop(result.id)
                    with self._lock:
                        self._current.remove(lease)
                    if store.complete(self.worker_id, lease, result):
                        self.committed += 1
                    else:
                        self.rejected += 1
                        self.log(f"result for {lease.request.id} rejected (lease lost)")
                if by_id:
                    released = store.release(self.worker_id, list(by_id.values()))
                    self.log(f"released {released} unfinished lease(s)")
                with self._lock:
                    self._current = []
            if self.exit_reason != "finished":
                self.exit_reason = "stopped"
        except Exception as exc:
            self.exit_reason = "error"
            self.log(f"error: {exc!r}")
            raise
        finally:
            self.stop.set()
            try:
                store.worker_exited(self.worker_id, self.exit_reason)
            finally:
                store.close()
            backend.close()
            self.log(
                f"exit ({self.exit_reason}): {self.batches} batches,"
                f" {self.committed} committed, {self.rejected} rejected"
            )
        return self.exit_reason
