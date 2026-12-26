import sqlite3

import pytest

from presafe.job import Request, Result
from presafe.store import Store


def make_requests(n: int) -> list[Request]:
    return [Request(id=f"r{i}", prompt=f"prompt {i}", max_tokens=8) for i in range(n)]


def result_for(lease, worker="w") -> Result:
    return Result(id=lease.request.id, text="out", tokens=3, finish_reason="eos", compute_s=0.5)


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "state.sqlite") as s:
        s.load_requests(make_requests(10))
        yield s


def test_load_is_idempotent(store):
    assert store.load_requests(make_requests(10)) == 10
    assert store.counts().pending == 10


def test_lease_in_file_order_and_marks_leased(store):
    leases = store.lease("a", 3, lease_s=10, now=100.0)
    assert [lo.request.id for lo in leases] == ["r0", "r1", "r2"]
    assert all(lo.gen == 1 and lo.attempt == 1 and lo.expires == 110.0 for lo in leases)
    c = store.counts(now=100.0)
    assert (c.pending, c.leased, c.done) == (7, 3, 0)
    # a second worker does not get the same requests
    more = store.lease("b", 3, lease_s=10, now=100.0)
    assert [lo.request.id for lo in more] == ["r3", "r4", "r5"]


def test_complete_once_and_only_once(store):
    (lease,) = store.lease("a", 1, lease_s=10, now=100.0)
    assert store.complete("a", lease, result_for(lease), now=101.0) is True
    assert store.complete("a", lease, result_for(lease), now=102.0) is False
    assert store.result_count() == 1
    assert store.counts().done == 1
    assert store.event_counts() == {"late_result_discarded": 1}


def test_expiry_race_first_commit_wins(store):
    (a_lease,) = store.lease("a", 1, lease_s=10, now=100.0)
    # a's lease expires; b reclaims the request
    (b_lease,) = store.lease("b", 1, lease_s=10, now=111.0)
    assert b_lease.request.id == a_lease.request.id
    assert b_lease.gen == 2 and b_lease.attempt == 2
    assert store.event_counts()["lease_reclaimed"] == 1
    # a finishes late: rejected. b finishes: accepted. Exactly one result.
    assert store.complete("a", a_lease, result_for(a_lease), now=112.0) is False
    assert store.complete("b", b_lease, result_for(b_lease), now=113.0) is True
    results = list(store.results())
    assert len(results) == 1 and results[0].worker_id == "b" and results[0].attempt == 2
    assert store.event_counts()["late_result_discarded"] == 1


def test_expired_but_unclaimed_lease_can_still_complete(store):
    (lease,) = store.lease("a", 1, lease_s=10, now=100.0)
    assert store.counts(now=120.0).expired == 1
    assert store.complete("a", lease, result_for(lease), now=120.0) is True


def test_renew_only_touches_own_current_leases(store):
    (a_lease,) = store.lease("a", 1, lease_s=10, now=100.0)
    assert store.renew("a", [a_lease], lease_s=10, now=105.0) == {"r0"}
    assert store.counts(now=114.0).expired == 0  # extended to 115
    (b_lease,) = store.lease("b", 1, lease_s=10, now=116.0)
    assert store.renew("a", [a_lease], lease_s=10, now=117.0) == set()
    assert store.renew("b", [b_lease], lease_s=10, now=117.0) == {"r0"}


def test_release_returns_to_pending_and_blocks_late_complete(store):
    leases = store.lease("a", 2, lease_s=10, now=100.0)
    assert store.release("a", leases, now=101.0) == 2
    assert store.counts().pending == 10
    assert store.complete("a", leases[0], result_for(leases[0]), now=102.0) is False
    (again,) = store.lease("b", 1, lease_s=10, now=103.0)
    assert again.request.id == "r0" and again.gen == 2


def test_complete_is_atomic_when_result_insert_fails(store, monkeypatch):
    (lease,) = store.lease("a", 1, lease_s=10, now=100.0)

    def boom(*args, **kwargs):
        raise sqlite3.OperationalError("disk full")

    monkeypatch.setattr(Store, "_insert_result", staticmethod(boom))
    with pytest.raises(sqlite3.OperationalError):
        store.complete("a", lease, result_for(lease), now=101.0)
    monkeypatch.undo()
    # the state change rolled back with the failed insert: still leased, no result
    assert store.counts().leased == 1 and store.result_count() == 0
    assert store.complete("a", lease, result_for(lease), now=102.0) is True


def test_two_connections_see_each_others_commits(tmp_path):
    path = tmp_path / "state.sqlite"
    with Store(path) as s1, Store(path) as s2:
        s1.load_requests(make_requests(4))
        l1 = s1.lease("a", 2, lease_s=10, now=100.0)
        l2 = s2.lease("b", 2, lease_s=10, now=100.0)
        assert {lo.request.id for lo in l1}.isdisjoint({lo.request.id for lo in l2})
        for lo in l1:
            assert s1.complete("a", lo, result_for(lo), now=101.0)
        for lo in l2:
            assert s2.complete("b", lo, result_for(lo), now=101.0)
        assert s1.counts().finished and s2.result_count() == 4
        assert [r.id for r in s2.results()] == ["r0", "r1", "r2", "r3"]


def test_worker_exit_first_writer_wins(store):
    store.worker_started("w1", pid=1, backend="fake", now=100.0)
    store.worker_ready("w1", now=101.0)
    assert store.heartbeat("w1", now=102.0) is False
    store.request_stop("w1")
    assert store.heartbeat("w1", now=103.0) is True
    store.worker_exited("w1", "soft_kill", now=104.0)
    store.worker_exited("w1", "clean", now=105.0)
    (w,) = store.workers()
    assert (w["exited_at"], w["exit_reason"], w["ready_at"]) == (104.0, "soft_kill", 101.0)


def test_worker_registration_keeps_earliest_start(store):
    store.worker_started("w1", pid=0, backend="fake", now=100.0)  # coordinator, at spawn
    store.worker_started("w1", pid=42, backend="fake", now=100.4)  # the worker itself
    (w,) = store.workers()
    assert (w["started_at"], w["pid"], w["last_seen"]) == (100.0, 42, 100.4)


def test_runs_and_finished_meta(store):
    run = store.start_run({"workers": 2}, now=100.0)
    assert store.get_meta("first_run_at") == 100.0
    store.finish_run(run, now=110.0)
    assert store.get_meta("finished_at") is None  # nothing done yet
    for lease in store.lease("a", 10, lease_s=10, now=111.0):
        store.complete("a", lease, result_for(lease), now=112.0)
    run2 = store.start_run({"workers": 1}, now=113.0)
    store.finish_run(run2, now=114.0)
    assert store.get_meta("finished_at") == 114.0
    stats = store.result_stats()
    assert (
        stats["count"] == 10 and stats["tokens"] == 30 and stats["compute_s"] == pytest.approx(5.0)
    )
    assert store.done_since(112.0) == 10


def grouped_store(tmp_path, groups=3, per_group=4):
    s = Store(tmp_path / "g.sqlite")
    reqs = []
    for i in range(groups * per_group):
        g = i % groups
        reqs.append(Request(id=f"g{g}-{i}", prompt=f"PREFIX-{g} body {i}", max_tokens=4))
    s.load_requests(reqs, group_by="prefix:8")
    return s


def test_lease_prefers_the_workers_group_then_the_largest(tmp_path):
    with grouped_store(tmp_path) as s:
        assert s.group_counts() == {"PREFIX-0": 4, "PREFIX-1": 4, "PREFIX-2": 4}
        first = s.lease("a", 2, lease_s=10, now=1.0)
        assert [lo.group for lo in first] == ["PREFIX-0", "PREFIX-0"]  # largest, ties by seq
        # a different worker is steered to the group with the most work left, not group 0
        other = s.lease("b", 2, lease_s=10, now=1.0)
        assert {lo.group for lo in other} == {"PREFIX-1"}
        # worker a asks for more than its group has left: its group first, then the largest other
        more = s.lease("a", 4, lease_s=10, now=1.0, prefer_group="PREFIX-0")
        assert [lo.group for lo in more] == ["PREFIX-0", "PREFIX-0", "PREFIX-2", "PREFIX-2"]
        assert s.counts(now=1.0).pending == 4 and s.counts(now=1.0).leased == 8


def test_lease_without_groups_is_file_order(tmp_path):
    with Store(tmp_path / "n.sqlite") as s:
        s.load_requests(
            [Request(id=f"r{i}", prompt=f"p{i}", max_tokens=1) for i in range(6)], "none"
        )
        assert [lo.request.id for lo in s.lease("a", 3, 10, now=1.0)] == ["r0", "r1", "r2"]
        assert [lo.request.id for lo in s.lease("b", 3, 10, now=1.0, prefer_group="")] == [
            "r3",
            "r4",
            "r5",
        ]


def test_old_state_file_gains_the_group_column(tmp_path):
    path = tmp_path / "old.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        "CREATE TABLE requests (id TEXT PRIMARY KEY, seq INTEGER NOT NULL UNIQUE,"
        " prompt TEXT NOT NULL, max_tokens INTEGER NOT NULL, params TEXT NOT NULL DEFAULT '{}',"
        " state TEXT NOT NULL DEFAULT 'pending', lease_owner TEXT,"
        " lease_gen INTEGER NOT NULL DEFAULT 0, lease_expires REAL, lease_started REAL,"
        " attempts INTEGER NOT NULL DEFAULT 0, done_at REAL);"
        "INSERT INTO requests (id, seq, prompt, max_tokens) VALUES ('x', 0, 'p', 1);"
    )
    conn.commit()
    conn.close()
    with Store(path) as s:
        (lease,) = s.lease("a", 1, 10, now=1.0)
        assert lease.request.id == "x" and lease.group == ""
