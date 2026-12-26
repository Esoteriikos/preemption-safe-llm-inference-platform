import json

import pytest

from presafe.backends.base import BackendConfig
from presafe.cli import main, submit
from presafe.coordinator import Coordinator, RunConfig
from presafe.pools import PoolConfig, PoolError, PoolEstimate, format_plan, parse_pool_spec, plan
from presafe.store import Store
from tests.double import DOUBLE, double_config


def test_parse_pool_spec_full():
    base = BackendConfig(name="vllm", model="m", extra={"dtype": "auto"})
    p = parse_pool_spec(
        "spot:workers=4,price=0.9,max_workers=8,chaos_mean_s=600,rate=0.8,waste=0.2,"
        "model=other,backend=vllm-server,opt.url=http://h:8000/v1",
        base,
        default_price=2.0,
        chaos_seed=7,
    )
    assert (p.name, p.workers, p.max_workers, p.price_per_gpu_hour) == ("spot", 4, 8, 0.9)
    assert p.backend.name == "vllm-server" and p.backend.model == "other"
    assert p.backend.extra == {"dtype": "auto", "url": "http://h:8000/v1"}
    assert p.chaos is not None and p.chaos.mean_interval_s == 600 and p.chaos.seed == 7
    assert (p.rate_prior, p.waste_prior, p.startup_prior_s) == (0.8, 0.2, 0.0)
    assert parse_pool_spec("a:startup=45", base, 1.0).startup_prior_s == 45.0
    assert p.to_dict()["chaos"]["seed"] == 7


def test_parse_pool_spec_defaults_and_errors():
    base = BackendConfig(name="vllm", model="m")
    p = parse_pool_spec("ondemand", base, default_price=3.0)
    assert (p.workers, p.max_workers, p.price_per_gpu_hour, p.chaos) == (1, 1, 3.0, None)
    assert p.backend is not base and p.backend.model == "m"
    for bad in (":workers=1", "a:workers", "a:nope=1", "a:workers=x", "a:workers=2,max_workers=1"):
        with pytest.raises(PoolError):
            parse_pool_spec(bad, base, 1.0)
    with pytest.raises(PoolError):
        PoolConfig(name="n", workers=-1)


def est(name, price, max_workers, rate, waste=0.0):
    return PoolEstimate(name, price, max_workers, rate, waste)


def test_plan_prefers_cheapest_per_request_without_deadline():
    pools = [est("spot", 1.0, 4, rate=1.0, waste=0.3), est("ondemand", 3.0, 4, rate=1.0)]
    p = plan(1000, None, pools)
    assert p.counts == {"spot": 1, "ondemand": 0} and p.deadline_met
    assert p.finish_s == pytest.approx(1000 / 0.7)
    assert p.cost == pytest.approx(1.0 / 3600 * 1000 / 0.7)


def test_plan_adds_fast_pool_only_as_the_deadline_needs():
    pools = [est("spot", 1.0, 4, rate=1.0), est("ondemand", 3.0, 4, rate=1.0)]
    loose = plan(1000, 1000.0, pools)
    assert loose.counts == {"spot": 1, "ondemand": 0}
    medium = plan(1000, 250.0, pools)  # four spot workers just make it
    assert medium.counts == {"spot": 4, "ondemand": 0} and medium.deadline_met
    tight = plan(1000, 200.0, pools)  # needs 5 workers' worth: all spot plus one on-demand
    assert tight.counts == {"spot": 4, "ondemand": 1} and tight.deadline_met
    assert tight.finish_s == pytest.approx(200.0)
    impossible = plan(1000, 10.0, pools)
    assert impossible.counts == {"spot": 4, "ondemand": 4} and not impossible.deadline_met
    text = format_plan(tight, pools)
    assert "spot" in text and "meets deadline" in text
    assert "MISSES" in format_plan(impossible, pools)


def test_startup_cost_makes_extra_workers_cost_more():
    pools = [PoolEstimate("a", 3600.0, 4, rate=1.0, waste=0.0, startup_s=60.0)]
    p = plan(1000, None, pools)
    assert p.counts == {"a": 1} and p.cost == pytest.approx(1000 + 60)
    p4 = plan(1000, 300.0, pools)
    assert p4.counts == {"a": 4} and p4.cost == pytest.approx(4 * (250 + 60))


def test_running_workers_startup_is_sunk():
    # the same pool twice over: "a" has two workers running, "b" would have to start
    a = PoolEstimate("a", 1.0, 2, rate=1.0, waste=0.0, startup_s=100.0, current=2)
    b = PoolEstimate("b", 1.0, 2, rate=1.1, waste=0.0, startup_s=100.0, current=0)
    p = plan(1000, None, [a, b])
    assert p.counts == {"a": 1, "b": 0}, "a slightly faster pool is not worth a cold start"
    b_free = PoolEstimate("b", 1.0, 2, rate=1.1, waste=0.0, startup_s=0.0, current=0)
    assert plan(1000, None, [a, b_free]).counts == {"a": 0, "b": 1}


def test_plan_edge_cases():
    assert plan(0, 10.0, [est("a", 1.0, 2, 1.0)]).counts == {"a": 0}
    nothing = plan(10, 10.0, [est("a", 1.0, 2, rate=0.0)])
    assert nothing.finish_s is None and not nothing.deadline_met
    pinned = plan(10, 10.0, [PoolEstimate("a", 1.0, 2, 1.0, 0.0, min_workers=2)])
    assert pinned.counts == {"a": 2}


def write_requests(path, n):
    with path.open("w", encoding="utf-8") as fh:
        for i in range(n):
            fh.write(json.dumps({"id": f"p{i}", "prompt": f"q {i}", "max_tokens": 16}) + "\n")


def two_pool_config(deadline_s, cheap_workers=2):
    """cheap: slow and preempted; fast: ten times the speed at ten times the price."""
    slow = double_config(per_token_s=0.01)
    fast = double_config(per_token_s=0.001)
    return RunConfig(
        batch_size=16,
        lease_s=5,
        grace_s=2,
        deadline_s=deadline_s,
        replan_s=0.5,
        pools=[
            PoolConfig(
                "cheap",
                workers=cheap_workers,
                max_workers=2,
                price_per_gpu_hour=1.0,
                backend=slow,
                rate_prior=60.0,
            ),
            PoolConfig(
                "fast",
                workers=0,
                max_workers=2,
                price_per_gpu_hour=10.0,
                backend=fast,
                rate_prior=500.0,
            ),
        ],
    )


def test_loose_deadline_uses_only_the_cheap_pool(tmp_path):
    reqs = tmp_path / "r.jsonl"
    write_requests(reqs, 300)
    job = tmp_path / "job"
    submit(reqs, job)
    r = Coordinator(job, two_pool_config(deadline_s=600)).run()
    assert r.finished
    # one cheap worker is enough and cheapest: the plan runs before the first spawn, so the
    # pool's configured two workers never start
    assert r.plans and r.plans[0]["counts"] == {"cheap": 1, "fast": 0}
    assert all(p["counts"] == {"cheap": 1, "fast": 0} for p in r.plans), r.plans
    with Store(job / "state.sqlite") as s:
        workers = s.workers()
        assert {w["pool"] for w in workers} == {"cheap"} and len(workers) == 1
        assert workers[0]["exit_reason"] == "finished"
        assert s.pool_stats()["cheap"]["done"] == 300
    assert r.status.pools["cheap"]["cost"] > 0 and "fast" not in r.status.pools


def test_tight_deadline_brings_in_the_fast_pool_and_scales_cheap_down(tmp_path):
    reqs = tmp_path / "r.jsonl"
    write_requests(reqs, 3000)
    job = tmp_path / "job"
    submit(reqs, job)
    r = Coordinator(job, two_pool_config(deadline_s=4.0)).run()
    assert r.finished
    # cheap is cheaper per request, so both cheap workers stay and fast ones are added
    first = r.plans[0]["counts"]
    assert first == {"cheap": 2, "fast": 2}, first
    with Store(job / "state.sqlite") as s:
        workers = s.workers()
        by_pool = {}
        for w in workers:
            by_pool.setdefault(w["pool"], []).append(w)
        assert "fast" in by_pool and all(w["price"] == 10.0 for w in by_pool["fast"])
        stats = s.pool_stats()
        assert stats["fast"]["done"] > 0 and stats["cheap"]["done"] > 0
        assert s.event_counts()["replan"] >= 1
    assert "pool fast" in __import__("presafe.status", fromlist=["format_status"]).format_status(
        r.status
    )


def test_scale_down_stops_extra_workers_cleanly(tmp_path):
    import time

    reqs = tmp_path / "r.jsonl"
    write_requests(reqs, 2000)
    job = tmp_path / "job"
    submit(reqs, job)
    cfg = two_pool_config(deadline_s=None, cheap_workers=2)
    cfg.pools[0].backend = double_config(per_token_s=0.02)
    co = Coordinator(job, cfg)
    with Store(job / "state.sqlite") as s:
        co.started = True
        co.fill_pools(s, time.time())
        assert len(co.alive_in("cheap")) == 2
        co.targets["cheap"] = 1
        co.fill_pools(s, time.time())
        assert len(co.alive_in("cheap")) == 1 and len(co.procs) == 2
        deadline = time.time() + 15
        while len(co.procs) > 1 and time.time() < deadline:
            co.reap(s, time.time())
            time.sleep(0.1)
        assert len(co.procs) == 1
        reasons = sorted(w["exit_reason"] or "alive" for w in s.workers())
        assert reasons == ["alive", "scaled_down"]
        assert s.event_counts()["scaled_down"] == 1
        assert s.counts().leased <= 16, "the stopped worker released its leases"
        co.shutdown(s, time.time())


def test_plan_command(tmp_path, capsys):
    rc = main(
        [
            "plan",
            "--remaining",
            "1000",
            "--deadline-s",
            "200",
            "--pool",
            "spot:max_workers=4,price=1,rate=1",
            "--pool",
            "ondemand:max_workers=4,price=3,rate=1",
            "--json",
        ]
    )
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["counts"] == {"spot": 4, "ondemand": 1}
    rc = main(
        ["plan", "--remaining", "10", "--deadline-s", "1", "--pool", "a:max_workers=1,rate=1"]
    )
    assert rc == 3 and "MISSES" in capsys.readouterr().out
    assert main(["plan", "--remaining", "10", "--pool", "a:max_workers=1"]) == 2


def test_run_with_pool_specs_on_the_cli(tmp_path, capsys):
    reqs = tmp_path / "r.jsonl"
    write_requests(reqs, 50)
    job = tmp_path / "job"
    rc = main(
        [
            "run",
            "--job",
            str(job),
            "--requests",
            str(reqs),
            "--backend",
            DOUBLE,
            "--pool",
            "a:workers=1,price=0.5",
            "--pool",
            "b:workers=1,price=5,opt.per_token_s=0.001",
            "--json",
        ]
    )
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["done"] == 50
    assert set(out["pools"]) == {"a", "b"}
    assert main(["run", "--job", str(job), "--pool", "x:workers=q", "--backend", DOUBLE]) == 2
