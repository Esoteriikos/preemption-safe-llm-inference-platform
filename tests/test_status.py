import pytest

from presafe.job import Request, Result
from presafe.status import compute_status, format_status, render_html
from presafe.store import Store


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "state.sqlite") as s:
        s.load_requests([Request(id=f"r{i}", prompt="p", max_tokens=4) for i in range(10)])
        yield s


def test_wasted_work_is_billed_minus_useful(store):
    store.start_run({}, now=100.0)
    # worker a: alive 100..120, loaded at 101, produced 4 results worth 2.0s each
    store.worker_started("a", 1, "fake", now=100.0)
    store.worker_ready("a", now=101.0)
    for lease in store.lease("a", 4, lease_s=30, now=101.0):
        res = Result(id=lease.request.id, text="t", tokens=4, finish_reason="length", compute_s=2.0)
        assert store.complete("a", lease, res, now=110.0)
    store.worker_exited("a", "hard_kill", now=120.0)
    # worker b: killed before it got ready, 100..105, nothing produced
    store.worker_started("b", 2, "fake", now=100.0)
    store.worker_exited("b", "hard_kill", now=105.0)
    # worker c: still alive at 'now', one late result rejected (compute 1.5s)
    store.worker_started("c", 3, "fake", now=110.0)
    store.worker_ready("c", now=110.5)
    (lease,) = store.lease("c", 1, lease_s=1, now=111.0)
    (release,) = store.lease("d", 1, lease_s=30, now=113.0)  # c's lease expired, d took it
    late = Result(id=lease.request.id, text="t", tokens=4, finish_reason="length", compute_s=1.5)
    assert store.complete("c", lease, late, now=114.0) is False
    store.add_event("kill_hard", "a", now=120.0)
    store.add_event("kill_hard", "b", now=105.0)

    st = compute_status(store, price_per_gpu_hour=3.6, now=130.0)
    assert st.total == 10 and st.done == 4 and st.leased == 1 and st.pending == 5
    assert st.billed_s == pytest.approx(20 + 5 + 20)  # a, b, c (alive, counted to now)
    assert st.useful_s == pytest.approx(8.0)
    assert st.startup_s == pytest.approx(1.0 + 5.0 + 0.5)  # b never got ready: its whole life
    assert st.rejected_s == pytest.approx(1.5)
    assert st.wasted_s == pytest.approx(45 - 8)
    assert st.wasted_fraction == pytest.approx(37 / 45)
    assert st.cost == pytest.approx(45 / 3600 * 3.6)
    assert st.cost_estimate_total is not None and st.cost_estimate_total > st.cost
    assert st.workers_alive == 1 and st.workers_total == 3
    assert st.kills_hard == 2 and st.results_rejected == 1 and st.leases_reclaimed == 1
    assert st.elapsed_s == pytest.approx(30.0)
    assert st.throughput_rps == pytest.approx(4 / 30)
    assert st.eta_s is not None and not st.finished

    text = format_status(st, "demo")
    assert "job demo" in text and "wasted" in text and "$0.0450" in text
    page = render_html(st, "demo", store.workers(), now=130.0)
    assert "hard_kill" in page and "alive" in page and "4 of 10 done" in page


def test_status_on_empty_untouched_job(store):
    st = compute_status(store, 2.0, now=50.0)
    assert st.billed_s == 0 and st.wasted_s == 0 and st.cost == 0 and st.eta_s is None
    assert "0.0%" in format_status(st)
