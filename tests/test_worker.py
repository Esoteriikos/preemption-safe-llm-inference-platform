import threading

import pytest

from presafe.backends.base import BackendConfig
from presafe.backends.fake import expected_result
from presafe.job import JobDir, Request, new_meta
from presafe.store import Store
from presafe.worker import Worker


def make_job(tmp_path, n, max_tokens=16):
    job = JobDir(tmp_path / "job")
    requests = [Request(id=f"r{i}", prompt=f"prompt {i}", max_tokens=max_tokens) for i in range(n)]
    job.write_meta(new_meta("t", tmp_path / "none.jsonl", requests))
    with Store(job.state_file) as s:
        s.load_requests(requests)
    return job, requests


def fake(**kw):
    return BackendConfig(name="fake", per_token_s=kw.pop("per_token_s", 0.0), **kw)


def test_worker_finishes_job_in_process(tmp_path):
    job, requests = make_job(tmp_path, 50)
    w = Worker(job.root, fake(), batch_size=8, lease_s=5, quiet=True)
    assert w.run() == "finished"
    with Store(job.state_file) as s:
        assert s.counts().finished
        results = {r.id: r for r in s.results()}
        assert len(results) == 50
        for r in requests:
            assert results[r.id].text == expected_result(0, r).text
            assert results[r.id].worker_id == w.worker_id and results[r.id].attempt == 1
        (rec,) = s.workers()
        assert rec["exit_reason"] == "finished" and rec["exited_at"] is not None
    assert (w.batches, w.committed, w.rejected) == (7, 50, 0)


def test_worker_stop_releases_unfinished_leases(tmp_path, monkeypatch):
    job, _ = make_job(tmp_path, 200, max_tokens=50)
    w = Worker(job.root, fake(per_token_s=0.001), batch_size=16, lease_s=5, quiet=True)
    # a preemption notice arrives right after the 20th commit, i.e. in the middle of a batch
    real_complete = Store.complete
    commits = {"n": 0}

    def counting_complete(self, *args, **kwargs):
        ok = real_complete(self, *args, **kwargs)
        commits["n"] += ok
        if commits["n"] == 20:
            w.request_stop("test")
        return ok

    monkeypatch.setattr(Store, "complete", counting_complete)
    assert w.run() == "stopped"
    with Store(job.state_file) as s:
        c = s.counts()
        assert c.leased == 0, "a stopped worker leaves nothing leased"
        assert 20 <= c.done < 200
        assert s.event_counts().get("lease_released", 0) > 0
        (rec,) = s.workers()
        assert rec["exit_reason"] == "stopped"
    # a second worker picks up the rest, nothing duplicated
    w2 = Worker(job.root, fake(), batch_size=16, lease_s=5, quiet=True)
    assert w2.run() == "finished"
    with Store(job.state_file) as s:
        assert s.result_count() == 200 and s.counts().finished


def test_coordinator_stop_flag_stops_worker(tmp_path):
    job, _ = make_job(tmp_path, 400, max_tokens=50)
    w = Worker(job.root, fake(per_token_s=0.002), batch_size=8, lease_s=0.3, quiet=True)

    def flag():
        with Store(job.state_file) as s:
            s.request_stop(w.worker_id)

    threading.Timer(0.2, flag).start()
    assert w.run() == "stopped"


def test_worker_reclaims_expired_leases_of_a_dead_worker(tmp_path):
    job, _ = make_job(tmp_path, 20)
    with Store(job.state_file) as s:
        dead = s.lease("ghost", 5, lease_s=0.01)
        assert len(dead) == 5
    w = Worker(job.root, fake(), batch_size=4, lease_s=5, quiet=True)
    assert w.run() == "finished"
    with Store(job.state_file) as s:
        assert s.result_count() == 20
        assert s.event_counts()["lease_reclaimed"] == 5
        assert s.result_stats()["retried"] == 5


@pytest.mark.parametrize("batch", [1, 3, 64])
def test_batch_sizes(tmp_path, batch):
    job, _ = make_job(tmp_path, 10)
    w = Worker(job.root, fake(), batch_size=batch, lease_s=5, quiet=True)
    assert w.run() == "finished"
    assert w.committed == 10
