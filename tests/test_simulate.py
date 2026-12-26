"""Kill traces and the interruption simulator, checked against real worker processes."""

import json
import time

import pytest

from presafe.chaos import ChaosConfig, ChaosTrace, TraceKill, read_trace, write_trace
from presafe.cli import main, submit
from presafe.coordinator import Coordinator, RunConfig
from presafe.job import read_requests
from presafe.simulate import SimConfig, Simulator, simulate, simulate_baseline, sweep_mean_interval
from presafe.store import Store
from tests.double import double_config, planned_length


def test_trace_round_trip_and_errors(tmp_path):
    p = tmp_path / "t.csv"
    write_trace(p, [TraceKill(5.0, True, "spot"), TraceKill(2.5, False)])
    kills = read_trace(p)
    assert kills == [TraceKill(2.5, False, None), TraceKill(5.0, True, "spot")]
    (tmp_path / "nohead.csv").write_text("1,hard\n")
    with pytest.raises(ValueError):
        read_trace(tmp_path / "nohead.csv")
    (tmp_path / "badkind.csv").write_text("t_s,kind\n1,medium\n")
    with pytest.raises(ValueError):
        read_trace(tmp_path / "badkind.csv")
    (tmp_path / "comment.csv").write_text("# from provider\nt_s,kind\n# x\n3,SOFT\n")
    assert read_trace(tmp_path / "comment.csv") == [TraceKill(3.0, False, None)]
    assert read_trace((tmp_path / "empty.csv").write_text("") or tmp_path / "empty.csv") == []


def test_chaos_trace_replays_in_order_and_postpones_without_victim():
    tr = ChaosTrace([TraceKill(2, True), TraceKill(1, False, "a")], start=10.0)
    assert tr.next_at == 11.0 and tr.pool() == "a" and not tr.due(10.5)
    tr.next_at = 11.4  # no victim at 11: the coordinator pushes the kill back a poll
    assert tr.due(11.4)
    assert tr.draw(11.4, ["w1"]) == ("w1", False)
    assert tr.due(12.0) and tr.draw(12.0, ["w1", "w2"])[1] is True
    assert not tr.due(99) and tr.next_at == float("inf") and tr.kills == 2


def write_requests(path, n, max_tokens=48):
    with path.open("w", encoding="utf-8") as fh:
        for i in range(n):
            fh.write(
                json.dumps({"id": f"s{i}", "prompt": f"prompt {i}", "max_tokens": max_tokens})
                + "\n"
            )


def test_coordinator_replays_a_trace_and_trace_command_exports_it(tmp_path, capsys):
    reqs = tmp_path / "r.jsonl"
    write_requests(reqs, 600)
    job = tmp_path / "job"
    submit(reqs, job)
    trace = [TraceKill(1.5, True), TraceKill(3.0, False)]
    cfg = RunConfig(
        workers=1,
        backend=double_config(per_token_s=0.01, startup_s=0.2),
        batch_size=16,
        lease_s=2.0,
        grace_s=3.0,
        chaos_trace=trace,
    )
    r = Coordinator(job, cfg).run()
    assert r.finished and (r.kills_hard, r.kills_soft) == (1, 1)
    with Store(job / "state.sqlite") as s:
        counts = s.event_counts()
        assert counts["kill_hard"] == 1 and counts["kill_soft"] == 1
        assert s.runs()[0]["params"]["chaos_trace"][0] == {"t_s": 1.5, "kind": "hard", "pool": None}
    out = tmp_path / "replay.csv"
    assert main(["trace", "--job", str(job), "--out", str(out)]) == 0
    replay = read_trace(out)
    assert [k.hard for k in replay] == [True, False]
    # kill times are measured from the run start; the coordinator polls every 0.2 s
    assert abs(replay[0].t_s - 1.5) < 1.0 and abs(replay[1].t_s - 3.0) < 1.0


def real_and_simulated(tmp_path, trace, n=400, lease_s=3.0):
    reqs = tmp_path / "r.jsonl"
    write_requests(reqs, n, max_tokens=48)
    job = tmp_path / "job"
    submit(reqs, job)
    backend = double_config(per_token_s=0.01, startup_s=0.3)
    t0 = time.time()
    r = Coordinator(
        job,
        RunConfig(
            workers=1,
            backend=backend,
            batch_size=16,
            lease_s=lease_s,
            grace_s=3.0,
            chaos_trace=trace,
        ),
    ).run()
    real_wall = time.time() - t0
    assert r.finished
    lengths = [planned_length(0, req) for req in read_requests(reqs)]
    sim = simulate(
        SimConfig(
            lengths,
            workers=1,
            batch_size=16,
            lease_s=lease_s,
            per_token_s=0.01,
            startup_s=0.3,
            trace=trace,
            grace_s=3.0,
        )
    )
    return r, real_wall, sim


def test_simulator_matches_a_real_run_without_kills(tmp_path):
    r, real_wall, sim = real_and_simulated(tmp_path, trace=[])
    assert sim.finished and sim.done == 400 and sim.batches == 25
    # the real run adds interpreter startup, a SQLite commit per result and polling; the
    # simulator is the decode schedule itself, so it comes out a little faster
    assert 0.3 < sim.wall_s / real_wall <= 1.1, (sim.wall_s, real_wall)
    assert sim.useful_s == pytest.approx(r.status.useful_s, rel=0.25)


def test_simulator_matches_a_real_run_with_kills(tmp_path):
    trace = [TraceKill(1.6, True), TraceKill(3.6, False)]
    r, real_wall, sim = real_and_simulated(tmp_path, trace=trace)
    assert (sim.kills_hard, sim.kills_soft) == (1, 1) == (r.kills_hard, r.kills_soft)
    assert sim.workers_total == 3 == r.status.workers_total
    # the hard kill leaves the unfinished part of a 16-request batch to expire and be
    # reclaimed; the soft kill releases the unfinished part of another at once. On a
    # loaded machine a kill can land while the worker is still starting, so the real
    # counts are bounded, not fixed.
    assert 1 <= sim.leases_reclaimed <= 16 and 1 <= sim.leases_released <= 16
    assert r.status.leases_reclaimed <= 16 and r.status.leases_released <= 16
    assert sim.retried_results == sim.leases_reclaimed + sim.leases_released
    assert r.status.retried_results == r.status.leases_reclaimed + r.status.leases_released
    assert 0.3 < sim.wall_s / real_wall <= 1.1, (sim.wall_s, real_wall)


def test_simulator_bookkeeping_is_consistent():
    cfg = SimConfig(
        [32] * 800,
        workers=2,
        batch_size=16,
        lease_s=5,
        per_token_s=0.01,
        startup_s=0.5,
        chaos=ChaosConfig(mean_interval_s=1.0, hard_fraction=0.5, seed=3),
    )
    r = simulate(cfg)
    assert r.finished and r.done == 800
    assert r.billed_s == pytest.approx(r.useful_s + r.wasted_s)
    assert r.wasted_s >= r.startup_s > 0 and r.kills_hard + r.kills_soft > 0
    assert r.workers_total == 2 + r.kills_hard + r.kills_soft
    assert r.cost == pytest.approx(r.billed_s / 3600 * 2.0)
    same = simulate(cfg)
    assert same.to_dict() == r.to_dict(), "a seed reproduces the run"
    sim = Simulator(cfg)
    sim.run()
    assert all(req.state == "done" for req in sim.reqs)


def test_simulator_timeout_and_no_kill_formula():
    cfg = SimConfig([10] * 160, workers=1, batch_size=16, per_token_s=0.1, startup_s=2.0)
    r = simulate(cfg)
    assert r.finished and r.wall_s == pytest.approx(2.0 + 10 * 0.1 * 10, abs=0.2)
    assert r.useful_s == pytest.approx(10.0, abs=1e-6)
    cut = simulate(SimConfig([10] * 160, workers=1, batch_size=16, per_token_s=0.1, timeout_s=3.0))
    assert not cut.finished and cut.done < 160 and cut.wall_s <= 3.2


def test_baseline_model():
    cfg = SimConfig([10] * 160, workers=1, batch_size=16, per_token_s=0.1, startup_s=2.0)
    b = simulate_baseline(cfg)
    assert b.finished and b.wall_s == pytest.approx(12.0) and b.wasted_s == pytest.approx(2.0)
    killed = simulate_baseline(
        SimConfig(
            [10] * 160,
            workers=1,
            batch_size=16,
            per_token_s=0.1,
            startup_s=2.0,
            trace=[TraceKill(5.0, True)],
        )
    )
    assert killed.finished and killed.wall_s == pytest.approx(17.0) and killed.workers_total == 2
    assert killed.wasted_s == pytest.approx(5.0 + 2.0)
    forever = simulate_baseline(
        SimConfig(
            [10] * 160,
            workers=1,
            batch_size=16,
            per_token_s=0.1,
            startup_s=2.0,
            chaos=ChaosConfig(mean_interval_s=1.0, hard_fraction=1.0, seed=1),
            timeout_s=100.0,
        )
    )
    assert not forever.finished and forever.wall_s == 100.0 and forever.useful_s == 0.0
    two = simulate_baseline(SimConfig([10] * 160, workers=2, batch_size=16, per_token_s=0.1))
    assert two.finished and two.wall_s == pytest.approx(5.0) and two.billed_s == pytest.approx(10.0)


def test_sweep_rows_have_both_sides():
    cfg = SimConfig(
        [16] * 320, workers=2, batch_size=16, lease_s=2, per_token_s=0.01, startup_s=0.5
    )
    rows = sweep_mean_interval(cfg, [None, 1.0], seeds=2)
    assert rows[0]["mean_interval_s"] is None and rows[0]["runs"] == 1
    assert rows[1]["runs"] == 2 and rows[1]["kills"] > 0
    assert (
        rows[1]["cost"] >= rows[0]["cost"] and rows[1]["baseline_cost"] >= rows[0]["baseline_cost"]
    )


def test_simulate_command(tmp_path, capsys):
    rc = main(
        [
            "simulate",
            "--count",
            "320",
            "--mean-tokens",
            "16",
            "--workers",
            "2",
            "--batch-size",
            "16",
            "--per-token-s",
            "0.01",
            "--startup-s",
            "0.5",
            "--chaos-mean-s",
            "1",
            "--json",
        ]
    )
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["platform"]["finished"] and out["baseline"]["total"] == 320
    rc = main(
        [
            "simulate",
            "--count",
            "320",
            "--mean-tokens",
            "16",
            "--per-token-s",
            "0.01",
            "--sweep",
            "none,2",
            "--seeds",
            "2",
        ]
    )
    text = capsys.readouterr().out
    assert rc == 0 and "| none |" in text and "| 2 |" in text
    reqs = tmp_path / "r.jsonl"
    write_requests(reqs, 40, max_tokens=8)
    trace = tmp_path / "t.csv"
    write_trace(trace, [TraceKill(0.1, False)])
    rc = main(
        [
            "simulate",
            "--requests",
            str(reqs),
            "--per-token-s",
            "0.01",
            "--chaos-trace",
            str(trace),
            "--workers",
            "1",
        ]
    )
    assert rc == 0 and "1 soft / 0 hard" in capsys.readouterr().out
    assert main(["simulate", "--per-token-s", "0.01"]) == 2
