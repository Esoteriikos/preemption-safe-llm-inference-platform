"""Fair shares and budgets across jobs on one set of workers."""

import json

import pytest

from presafe.cli import main, submit
from presafe.fleet import Fleet, FleetConfig, hold_targets, share_targets
from presafe.job import JobDir, JobError
from presafe.store import Store
from tests.double import DOUBLE, double_config


def test_share_targets_follow_weights_and_demand():
    w = {"a": 3.0, "b": 1.0}
    assert share_targets(4, w, {"a": 10, "b": 10}, {"a": 0, "b": 0}) == {"a": 3, "b": 1}
    # a job that needs less than its share gives the rest back
    assert share_targets(4, w, {"a": 1, "b": 10}, {"a": 0, "b": 0}) == {"a": 1, "b": 3}
    # a job with no demand gets nothing, even with weight
    assert share_targets(4, w, {"a": 0, "b": 10}, {"a": 0, "b": 0}) == {"a": 0, "b": 4}
    # equal weights, one worker: the job served least per weight so far gets it
    e = {"a": 1.0, "b": 1.0}
    assert share_targets(1, e, {"a": 5, "b": 5}, {"a": 10.0, "b": 2.0}) == {"a": 0, "b": 1}
    assert share_targets(1, e, {"a": 5, "b": 5}, {"a": 1.0, "b": 2.0}) == {"a": 1, "b": 0}
    # rounding with three jobs never exceeds capacity
    t = share_targets(5, {"a": 1.0, "b": 1.0, "c": 1.0}, {"a": 9, "b": 9, "c": 9}, {})
    assert sum(t.values()) == 5 and min(t.values()) >= 1
    assert share_targets(0, w, {"a": 1, "b": 1}, {}) == {"a": 0, "b": 0}
    assert share_targets(3, {}, {}, {}) == {}


def write_requests(path, n, max_tokens=24):
    with path.open("w", encoding="utf-8") as fh:
        for i in range(n):
            fh.write(
                json.dumps({"id": f"f{i}", "prompt": f"p {i}", "max_tokens": max_tokens}) + "\n"
            )


def make_job(tmp_path, name, n, **kw):
    reqs = tmp_path / f"{name}.jsonl"
    write_requests(reqs, n)
    job = tmp_path / name
    submit(reqs, job, name=name, **kw)
    return job


def test_submit_records_owner_weight_and_budget(tmp_path):
    job = make_job(tmp_path, "a", 10, owner="ann", weight=3.0, budget_usd=1.5)
    meta = JobDir(job).read_meta()
    assert (meta["owner"], meta["weight"], meta["budget_usd"], meta["format"]) == (
        "ann",
        3.0,
        1.5,
        3,
    )
    with pytest.raises(JobError):
        make_job(tmp_path, "bad", 10, weight=0)
    with pytest.raises(JobError):
        make_job(tmp_path, "bad2", 10, budget_usd=-1)


def fleet_config(workers, **kw):
    return FleetConfig(
        workers=workers,
        backend=double_config(per_token_s=0.01, startup_s=0.2),
        batch_size=8,
        lease_s=5.0,
        grace_s=3.0,
        tick_s=0.3,
        price_per_gpu_hour=3600.0,  # $1 per worker second, so budgets read as seconds
        **kw,
    )


def test_weighted_shares_over_a_run(tmp_path):
    a = make_job(tmp_path, "heavy", 640, owner="ann", weight=3.0)
    b = make_job(tmp_path, "light", 640, owner="bob", weight=1.0)
    result = Fleet([a, b], fleet_config(4)).run()
    assert result["finished"]
    heavy, light = result["jobs"]
    assert heavy["done"] == 640 and light["done"] == 640
    # while both had work, heavy held 3 of 4 workers
    both_active = [h for h in result["history"] if all(d < 640 for d in h["done"])]
    # (the first tick may still be filling, and heavy's target drops when it has fewer
    # batches left than its share)
    at_share = sum(h["targets"] == [3, 1] for h in both_active)
    assert both_active and at_share >= 0.7 * len(both_active), [h["targets"] for h in both_active]
    # once heavy finished, light got the whole fleet
    after = [h for h in result["history"] if h["done"][0] == 640 and h["done"][1] < 640]
    # (its target drops again at the very end, when fewer batches than workers are left)
    assert after and max(h["targets"][1] for h in after) == 4
    # worker seconds (spend at $1 per worker second) went 3:1 while both had work
    last = both_active[-1]["spent_usd"]
    assert 2.2 < last[0] / last[1] < 3.8, last
    with Store(a / "state.sqlite") as s:
        assert "budget_exhausted" not in s.event_counts()


def test_hold_keeps_a_fresh_worker_with_its_job():
    weights = {0: 3.0, 1: 1.0, 2: 2.0}
    demand = {0: 50, 1: 50, 2: 50}
    current = {0: 2, 1: 1, 2: 1}
    # rounding now wants the spare slot on job 2, but job 1 got it a second ago
    wanted = {0: 2, 1: 0, 2: 2}
    kept = hold_targets(wanted, current, {1: 100.0}, 101.0, 30.0, 4, weights, demand, {})
    assert kept == current
    # after the hold the slot moves
    assert hold_targets(wanted, current, {1: 100.0}, 131.0, 30.0, 4, weights, demand, {}) == wanted
    # a job that ran out of work is not held, whatever it was given
    assert (
        hold_targets(wanted, current, {1: 100.0}, 101.0, 30.0, 4, weights, {0: 50, 2: 50}, {})
        == wanted
    )
    # a held spare never costs another job a whole worker its weight entitles it to:
    # cara holds the spare, so bob waits for it instead of ann dropping to one worker
    kept = hold_targets(
        {0: 2, 1: 1, 2: 1},
        {0: 2, 1: 0, 2: 2},
        {2: 100.0},
        101.0,
        30.0,
        4,
        weights,
        demand,
        {0: 9.0, 1: 0.0, 2: 9.0},
    )
    assert kept == {0: 2, 1: 0, 2: 2}
    # the fleet never exceeds its size: held workers come off the others' share
    wanted = {0: 3, 1: 0, 2: 1}
    kept = hold_targets(wanted, {0: 2, 1: 1, 2: 1}, {1: 100.0}, 101.0, 30.0, 4, weights, demand, {})
    assert kept[1] == 1 and sum(kept.values()) == 4


def test_a_spare_slot_is_not_passed_around_every_tick(tmp_path):
    """Three weights on four workers leave one slot to share by turns. Each turn must
    last long enough to do work: a model load that is stopped before its first batch
    is pure waste (the fleet run behind the README picture lost 46 processes that way
    before the hold existed)."""
    jobs = [
        make_job(tmp_path, "ann", 480, owner="ann", weight=3.0),
        make_job(tmp_path, "bob", 160, owner="bob", weight=1.0),
        make_job(tmp_path, "cara", 320, owner="cara", weight=2.0),
    ]
    hold = 3.0
    result = Fleet(jobs, fleet_config(4, hold_s=hold)).run()
    assert result["finished"] and result["wall_s"] > 4
    # from the fleet's own record: while a job had work, its target never fell within
    # the hold of its last rise
    history = result["history"]
    totals = [480, 160, 320]
    raised = [history[0]["t"]] * 3
    for prev, h in zip(history, history[1:], strict=False):
        for i in range(3):
            if h["targets"][i] > prev["targets"][i]:
                raised[i] = h["t"]
            elif h["targets"][i] < prev["targets"][i] and totals[i] - h["done"][i] > 4 * 8:
                assert h["t"] - raised[i] >= hold - 0.5, (i, h, raised)
    # and in the stores: a process started while every job still had work did work
    ends = []
    for job in jobs:
        with Store(job / "state.sqlite") as s:
            ends.append(s.result_stats()["last_at"])
    first_finish = min(ends)
    idle = 0
    for job in jobs:
        with Store(job / "state.sqlite") as s:
            for w in s.workers():
                if w["started_at"] > first_finish - 2 * hold:
                    continue
                n = s._conn.execute(
                    "SELECT COUNT(*) FROM results WHERE worker_id = ?", (w["worker_id"],)
                ).fetchone()[0]
                idle += n == 0
    assert idle <= 1, idle


def test_budget_stops_a_job_and_resume_continues_it(tmp_path):
    a = make_job(tmp_path, "capped", 2000, owner="ann", budget_usd=1.5)
    b = make_job(tmp_path, "free", 160, owner="bob")
    result = Fleet([a, b], fleet_config(2)).run()
    assert not result["finished"]
    capped, free = result["jobs"]
    assert free["finished"] and not capped["finished"] and capped["budget_exhausted"]
    assert capped["spent_usd"] >= 1.5
    # the budget was checked every tick, so the overshoot is bounded by one tick plus
    # the grace period of the stop
    assert capped["spent_usd"] < 1.5 + 2 * (0.3 + 3.0) * 2, capped["spent_usd"]
    with Store(a / "state.sqlite") as s:
        assert s.event_counts()["budget_exhausted"] == 1
        done_at_stop = s.counts().done
        assert 0 < done_at_stop < 2000
        assert all(w["exit_reason"] in ("scaled_down", "stopped") for w in s.workers())
    # raise the budget and resume as an ordinary job
    meta = JobDir(a).read_meta()
    meta["budget_usd"] = None
    JobDir(a).write_meta(meta)
    rc = main(
        [
            "resume",
            "--job",
            str(a),
            "--workers",
            "2",
            "--backend",
            DOUBLE,
            "--batch-size",
            "16",
            "--lease-s",
            "5",
            "--backend-opt",
            "per_token_s=0.001",
        ]
    )
    assert rc == 0
    with Store(a / "state.sqlite") as s:
        assert s.counts().done == 2000


def test_fleet_command_and_status_line(tmp_path, capsys):
    a = make_job(tmp_path, "a", 64, owner="ann", weight=2.0, budget_usd=100.0)
    b = make_job(tmp_path, "b", 64, owner="bob")
    rc = main(
        [
            "fleet",
            "--job",
            str(a),
            "--job",
            str(b),
            "--workers",
            "2",
            "--backend",
            DOUBLE,
            "--backend-opt",
            "per_token_s=0.001",
            "--batch-size",
            "8",
            "--tick-s",
            "0.2",
            "--deadline-s",
            "600",
            "--json",
        ]
    )
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["finished"] and [j["done"] for j in out["jobs"]] == [64, 64]
    with Store(JobDir(a).state_file) as store:
        assert store.runs()[-1]["params"]["deadline_s"] == 600.0
    rc = main(
        [
            "fleet",
            "--job",
            str(a),
            "--job",
            str(b),
            "--workers",
            "1",
            "--backend",
            DOUBLE,
            "--backend-opt",
            "per_token_s=0.001",
            "--batch-size",
            "8",
        ]
    )
    text = capsys.readouterr().out
    assert rc == 0 and "finished" in text and "owner ann" in text and "weight 2" in text
    assert main(["status", "--job", str(a)]) == 0
    text = capsys.readouterr().out
    assert "owner      ann  weight 2  budget $100.00" in text
    assert main(["fleet", "--job", str(tmp_path / "missing"), "--backend", DOUBLE]) == 2
