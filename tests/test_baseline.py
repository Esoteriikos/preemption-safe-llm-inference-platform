import json

from presafe.backends.base import BackendConfig
from presafe.backends.fake import expected_result
from presafe.baseline import BaselineConfig, run_attempt, run_baseline
from presafe.chaos import ChaosConfig
from presafe.cli import main
from presafe.job import iter_results, read_requests


def write_requests(path, n, max_tokens=20):
    with path.open("w", encoding="utf-8") as fh:
        for i in range(n):
            fh.write(
                json.dumps({"id": f"b{i}", "prompt": f"p{i}", "max_tokens": max_tokens}) + "\n"
            )


def test_attempt_writes_results_in_order(tmp_path):
    reqs = tmp_path / "r.jsonl"
    write_requests(reqs, 37)
    out = tmp_path / "out.jsonl"
    assert run_attempt(reqs, out, BackendConfig(name="fake", per_token_s=0.0), 8) == 37
    rows = list(iter_results(out))
    assert [r["id"] for r in rows] == [r.id for r in read_requests(reqs)]
    assert rows[3]["text"] == expected_result(0, read_requests(reqs)[3]).text


def test_baseline_without_chaos_finishes_first_time(tmp_path):
    reqs = tmp_path / "r.jsonl"
    write_requests(reqs, 40)
    out = tmp_path / "out.jsonl"
    r = run_baseline(reqs, out, BaselineConfig(backend=BackendConfig(per_token_s=0.0)))
    assert r.finished and r.attempts == 1 and r.kills == 0 and r.results == 40
    assert r.billed_s > r.useful_s > 0 and r.wasted_s == r.billed_s - r.useful_s


def test_baseline_restarts_from_scratch_after_kills(tmp_path):
    reqs = tmp_path / "r.jsonl"
    write_requests(reqs, 100, max_tokens=30)
    out = tmp_path / "out.jsonl"
    # two kills early on, then the third attempt runs undisturbed
    cfg = BaselineConfig(
        backend=BackendConfig(per_token_s=0.002, startup_s=0.1),
        batch_size=8,
        chaos=ChaosConfig(mean_interval_s=0.5, seed=3, max_kills=2),
        timeout_s=300,
    )
    r = run_baseline(reqs, out, cfg)
    assert r.finished, r
    assert r.kills == 2 and r.attempts == 3
    assert r.results == 100 and out.exists()
    # every lost attempt is wasted in full, including its startup
    assert r.wasted_s > r.kills * 0.1


def test_baseline_timeout(tmp_path):
    reqs = tmp_path / "r.jsonl"
    write_requests(reqs, 2000, max_tokens=60)
    out = tmp_path / "out.jsonl"
    cfg = BaselineConfig(backend=BackendConfig(per_token_s=0.01), timeout_s=0.5)
    r = run_baseline(reqs, out, cfg)
    assert not r.finished and r.timed_out and not out.exists()


def test_baseline_cli(tmp_path, capsys):
    reqs = tmp_path / "r.jsonl"
    write_requests(reqs, 30)
    out = tmp_path / "out.jsonl"
    rc = main(["baseline", str(reqs), "--out", str(out), "--per-token-s", "0", "--json"])
    assert rc == 0
    d = json.loads(capsys.readouterr().out)
    assert d["finished"] and d["results"] == 30
