"""The dashboard's data, page and server, without a browser."""

import json
import threading
import time
import urllib.request

import pytest

from presafe.chaos import TraceKill
from presafe.cli import main, submit
from presafe.coordinator import Coordinator, RunConfig
from presafe.job import JobDir
from presafe.ui import UiServer, job_snapshot, render_page, write_snapshot
from tests.double import double_config


def write_requests(path, n, max_tokens=12):
    with path.open("w", encoding="utf-8") as fh:
        for i in range(n):
            prompt = f'ask {i} <script>alert({i})</script> & "quotes"'
            fh.write(json.dumps({"id": f"u{i}", "prompt": prompt, "max_tokens": max_tokens}) + "\n")


@pytest.fixture(scope="module")
def finished_job(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ui")
    reqs = tmp / "r.jsonl"
    write_requests(reqs, 300)
    job = tmp / "job"
    submit(reqs, job, name="ui-demo", owner="ann", weight=2.0, budget_usd=5.0)
    r = Coordinator(
        job,
        RunConfig(
            workers=2,
            backend=double_config(per_token_s=0.005, startup_s=0.1),
            batch_size=16,
            lease_s=2.0,
            grace_s=1.0,
            chaos_trace=[TraceKill(0.6, True), TraceKill(1.6, False)],
            deadline_s=120.0,
            replan_s=100.0,
        ),
    ).run()
    assert r.finished
    return job


def test_snapshot_has_every_panel(finished_job):
    snap = job_snapshot(JobDir(finished_job), 2.0)
    assert snap["name"] == "ui-demo" and snap["owner"] == "ann" and snap["weight"] == 2.0
    assert snap["budget_usd"] == 5.0 and snap["test_engine"] is True
    assert snap["engine"].startswith("tests.double")
    st = snap["status"]
    assert st["finished"] and st["done"] == 300 and snap["results"] == 300
    assert len(snap["workers"]) == st["workers_total"] >= 3
    kinds = {w["exit_reason"] for w in snap["workers"]}
    assert "hard_kill" in kinds and "finished" in kinds, kinds
    assert sum(w["results"] for w in snap["workers"]) == 300
    assert len(snap["kills"]) == st["kills_soft"] + st["kills_hard"] == 2
    assert [k["hard"] for k in snap["kills"]] == [True, False]
    assert snap["deadline"]["deadline_s"] == 120.0 and snap["deadline"]["met"]
    se = snap["series"]
    assert (
        len(se["buckets"]) == len(se["results_per_s"]) == len(se["alive"]) == len(se["reclaimed"])
    )
    assert sum(
        se["results_per_s"][i] * se["width_s"] for i in range(len(se["buckets"]))
    ) == pytest.approx(300, abs=1)
    assert max(se["alive"]) >= 1
    req = snap["requests"]
    assert req["total"] == 300 and req["matching"] == 300 and len(req["rows"]) == 200
    row = req["rows"][0]
    assert row["seq"] == 0 and row["state"] == "done" and row["worker"] and row["attempts"] >= 1


def test_snapshot_filters_and_sorts(finished_job):
    job = JobDir(finished_job)
    s = job_snapshot(job, 2.0, q="u29", limit=50)["requests"]
    assert s["matching"] == 11 and all("u29" in r["id"] for r in s["rows"])  # u29, u290..u299
    s = job_snapshot(job, 2.0, q="ask 7 ", limit=50)["requests"]
    assert s["matching"] == 1 and s["rows"][0]["id"] == "u7"
    s = job_snapshot(job, 2.0, state="pending")["requests"]
    assert s["matching"] == 0 and s["rows"] == []
    s = job_snapshot(job, 2.0, sort="attempts", limit=5)["requests"]
    attempts = [r["attempts"] for r in s["rows"]]
    assert attempts == sorted(attempts, reverse=True)
    s = job_snapshot(job, 2.0, sort="tokens", limit=5)["requests"]
    tokens = [r["tokens"] for r in s["rows"]]
    assert tokens == sorted(tokens, reverse=True)


def test_page_inlines_and_escapes(finished_job, tmp_path):
    out = tmp_path / "snap.html"
    payload = write_snapshot([JobDir(finished_job)], out, 2.0)
    text = out.read_text(encoding="utf-8")
    assert "/*__PRESAFE_DATA__*/null" not in text
    # a prompt containing a script tag cannot close the page's script block
    assert "</script> &" not in text and "<\\/script> &" in text
    assert payload["jobs"][0]["requests"]["embedded"] == 300
    live = render_page(None)
    assert "/*__PRESAFE_DATA__*/null" in live and "api/state" in live
    assert "https://" not in live and "http://" not in live, "no outside requests"


def test_snapshot_of_an_empty_job(tmp_path):
    reqs = tmp_path / "r.jsonl"
    write_requests(reqs, 5)
    job = tmp_path / "job"
    submit(reqs, job)
    snap = job_snapshot(JobDir(job), 2.0)
    assert snap["workers"] == [] and snap["kills"] == [] and snap["deadline"] is None
    assert snap["status"]["done"] == 0 and snap["requests"]["total"] == 5
    assert snap["engine"] == "none" and not snap["test_engine"]
    assert len(snap["series"]["buckets"]) >= 1


def fetch(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.status, r.headers.get("Content-Type", ""), r.read()


def test_server_serves_page_and_state(finished_job, tmp_path):
    reqs = tmp_path / "r2.jsonl"
    write_requests(reqs, 20)
    other = tmp_path / "other"
    submit(reqs, other, name="other", owner="bob")
    server = UiServer([JobDir(finished_job), JobDir(other)], 2.0, port=0)
    server.start()
    try:
        assert server.url.startswith("http://127.0.0.1:")
        code, ctype, body = fetch(server.url)
        assert code == 200 and ctype.startswith("text/html") and b"<title>presafe" in body
        code, ctype, body = fetch(server.url + "api/state?job=0&q=u1&limit=10")
        assert code == 200 and ctype.startswith("application/json")
        payload = json.loads(body)
        assert [j["name"] for j in payload["jobs"]] == ["ui-demo", "other"]
        assert (
            payload["jobs"][0]["requests"]["matching"] == 111
            and len(payload["jobs"][0]["requests"]["rows"]) == 10
        )
        assert (
            payload["jobs"][1]["requests"]["rows"] == []
            and payload["jobs"][1]["status"]["done"] == 0
        )
        code, _, body = fetch(server.url + "api/state?job=1")
        assert json.loads(body)["jobs"][1]["requests"]["total"] == 20
        with pytest.raises(urllib.error.HTTPError) as exc:
            fetch(server.url + "nope")
        assert exc.value.code == 404
    finally:
        server.stop()


def test_server_reflects_a_running_job(tmp_path):
    reqs = tmp_path / "r.jsonl"
    write_requests(reqs, 400)
    job = tmp_path / "job"
    submit(reqs, job)
    server = UiServer([JobDir(job)], 2.0, port=0)
    server.start()
    seen = []

    def poll():
        deadline = time.time() + 30
        while time.time() < deadline:
            _, _, body = fetch(server.url + "api/state")
            seen.append(json.loads(body)["jobs"][0]["status"]["done"])
            if seen[-1] >= 400:
                return
            time.sleep(0.2)

    t = threading.Thread(target=poll)
    t.start()
    r = Coordinator(
        job,
        RunConfig(workers=1, backend=double_config(per_token_s=0.01), batch_size=16, lease_s=5),
    ).run()
    t.join()
    server.stop()
    assert r.finished and seen[-1] == 400
    assert len(set(seen)) >= 3, "the state moved while the job ran"
    assert seen == sorted(seen)


def test_status_html_and_ui_cli_errors(finished_job, tmp_path, capsys):
    out = tmp_path / "page.html"
    assert main(["status", "--job", str(finished_job), "--html", str(out)]) == 0
    assert out.exists() and "ui-demo" in out.read_text(encoding="utf-8")
    assert main(["ui", "--job", str(tmp_path / "missing")]) == 2
