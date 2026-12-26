"""End-to-end tests through the CLI with real worker subprocesses."""

import json
from pathlib import Path

import pytest

from presafe.cli import main
from presafe.job import iter_results, read_requests
from presafe.store import Store
from presafe.worker import Worker
from tests.double import DOUBLE, double_config, expected_result

B = ["--backend", DOUBLE]


def opt(**kw):
    out = []
    for k, v in kw.items():
        out += ["--backend-opt", f"{k}={v}"]
    return out


def write_requests(path: Path, n: int, max_tokens: int = 24) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for i in range(n):
            fh.write(
                json.dumps({"id": f"q{i}", "prompt": f"say {i}", "max_tokens": max_tokens}) + "\n"
            )


def check_complete(job: Path, requests_path: Path) -> None:
    requests = read_requests(requests_path)
    assert main(["results", "--job", str(job)]) == 0
    rows = list(iter_results(job / "results.jsonl"))
    assert [r["id"] for r in rows] == [r.id for r in requests], "one result per request, in order"
    for req, row in zip(requests, rows, strict=True):
        exp = expected_result(0, req)
        assert (row["text"], row["tokens"], row["finish_reason"]) == (
            exp.text,
            exp.tokens,
            exp.finish_reason,
        )


def test_run_submits_and_finishes(tmp_path, capsys):
    reqs = tmp_path / "r.jsonl"
    write_requests(reqs, 120)
    job = tmp_path / "job"
    rc = main(
        [
            "run",
            "--job",
            str(job),
            "--requests",
            str(reqs),
            "--workers",
            "2",
            *B,
            *opt(per_token_s=0.001),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "submitted 120 requests" in out and "100.0%  finished" in out
    check_complete(job, reqs)
    with Store(job / "state.sqlite") as s:
        assert s.result_count() == 120
        workers = s.workers()
        assert len(workers) == 2 and all(w["exit_reason"] == "finished" for w in workers)
        assert len(s.runs()) == 1 and s.runs()[0]["finished_at"] is not None


def test_timeout_then_resume_has_no_gaps_or_duplicates(tmp_path, capsys):
    reqs = tmp_path / "r.jsonl"
    write_requests(reqs, 400, max_tokens=40)
    job = tmp_path / "job"
    assert main(["submit", str(reqs), "--job", str(job)]) == 0
    # some progress first, in-process so it does not depend on timing
    w = Worker(job, double_config(), batch_size=8, lease_s=5, quiet=True)
    real_complete = Store.complete
    commits = {"n": 0}

    def stop_after_37(self, *args, **kwargs):
        ok = real_complete(self, *args, **kwargs)
        commits["n"] += ok
        if commits["n"] == 37:
            w.request_stop("test")
        return ok

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Store, "complete", stop_after_37)
        assert w.run() == "stopped"
    # then a run that cannot finish in time: 363 requests of 40 steps at 4 ms each need > 7 s
    common = ["--workers", "2", "--batch-size", "8", "--grace-s", "2", *B]
    slow = opt(per_token_s=0.004)
    rc = main(["run", "--job", str(job), "--timeout-s", "1.5", "--lease-s", "2", *common, *slow])
    out = capsys.readouterr().out
    assert rc == 3 and "timed out" in out
    with Store(job / "state.sqlite") as s:
        c = s.counts()
        assert 37 <= c.done < 400
    assert main(["results", "--job", str(job)]) == 2  # refuses a partial export
    assert (
        main(["results", "--job", str(job), "--partial", "--out", str(tmp_path / "p.jsonl")]) == 0
    )
    rc = main(["resume", "--job", str(job), "--lease-s", "2", *common])
    out = capsys.readouterr().out
    assert rc == 0, out
    check_complete(job, reqs)
    with Store(job / "state.sqlite") as s:
        assert len(s.runs()) == 2
        assert s.get_meta("finished_at") is not None


def test_resume_reclaims_leases_of_a_dead_worker(tmp_path):
    reqs = tmp_path / "r.jsonl"
    write_requests(reqs, 60)
    job = tmp_path / "job"
    assert main(["submit", str(reqs), "--job", str(job)]) == 0
    with Store(job / "state.sqlite") as s:
        s.worker_started("ghost", pid=0, backend="double")
        assert len(s.lease("ghost", 10, lease_s=0.0)) == 10  # expires at once
    assert main(["resume", "--job", str(job), "--workers", "1", *B]) == 0
    check_complete(job, reqs)
    with Store(job / "state.sqlite") as s:
        assert s.event_counts()["lease_reclaimed"] == 10


def test_submit_refuses_existing_job_and_bad_file(tmp_path, capsys):
    reqs = tmp_path / "r.jsonl"
    write_requests(reqs, 3)
    job = tmp_path / "job"
    assert main(["submit", str(reqs), "--job", str(job)]) == 0
    assert main(["submit", str(reqs), "--job", str(job)]) == 2
    assert "already holds a job" in capsys.readouterr().err
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "a"}\n')
    assert main(["submit", str(bad), "--job", str(tmp_path / "job2")]) == 2
    assert main(["resume", "--job", str(tmp_path / "nothing")]) == 2


def test_status_text_json_and_html(tmp_path, capsys):
    reqs = tmp_path / "r.jsonl"
    write_requests(reqs, 40)
    job = tmp_path / "job"
    assert main(["submit", str(reqs), "--job", str(job)]) == 0
    assert main(["status", "--job", str(job)]) == 0
    out = capsys.readouterr().out
    assert "pending      40" in out and "0.0%" in out
    assert main(["run", "--job", str(job), "--workers", "1", "--json", *B]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["finished"] and summary["done"] == 40 and summary["billed_s"] > 0
    html = tmp_path / "dash.html"
    assert (
        main(
            [
                "status",
                "--job",
                str(job),
                "--json",
                "--html",
                str(html),
                "--price-per-gpu-hour",
                "3",
            ]
        )
        == 0
    )
    st = json.loads(capsys.readouterr().out)
    # each worker is billed at the price of the pool it ran in (2.0, the run's default);
    # the status price only applies to workers without one
    assert st["price_per_gpu_hour"] == 3.0
    assert st["cost"] == pytest.approx(st["billed_s"] / 3600 * 2)
    assert st["pools"]["default"]["done"] == 40
    assert st["wasted_s"] == pytest.approx(st["billed_s"] - st["useful_s"])
    text = html.read_text(encoding="utf-8")
    # the page carries the whole snapshot inline: 40 results, every worker, the request list
    assert "/*__PRESAFE_DATA__*/null" not in text and '"results":40' in text
    assert '"exit_reason":"finished"' in text and '"seq":39' in text


def test_gen_writes_valid_requests(tmp_path):
    out = tmp_path / "g.jsonl"
    assert (
        main(["gen", "--count", "25", "--out", str(out), "--min-tokens", "4", "--max-tokens", "9"])
        == 0
    )
    reqs = read_requests(out)
    assert len(reqs) == 25 and all(4 <= r.max_tokens <= 9 for r in reqs)
    assert len({r.id for r in reqs}) == 25
