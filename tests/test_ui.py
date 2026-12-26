"""The dashboard's data, page and server, without a browser."""

import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from presafe.cli import main, submit
from presafe.coordinator import Coordinator, RunConfig
from presafe.job import JobDir
from presafe.ui import UiServer, job_snapshot, render_page, write_snapshot
from tests.double import double_config
from tests.recorded import BATCH_S, PLAN, T0, record_job, write_requests


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    return record_job(tmp_path_factory.mktemp("ui"), "ui-demo")


def test_snapshot_has_every_panel(recorded):
    snap = job_snapshot(JobDir(recorded["job"]), 2.0)
    assert snap["name"] == "ui-demo" and snap["owner"] == "ann" and snap["weight"] == 2.0
    assert snap["budget_usd"] == 5.0 and snap["test_engine"] is True
    assert snap["engine"].startswith("tests.double")
    st = snap["status"]
    assert st["finished"] and st["done"] == 720 and snap["results"] == 720
    assert [w["id"] for w in snap["workers"]] == list(PLAN)
    assert [w["exit_reason"] for w in snap["workers"]] == [
        "hard_kill",
        "soft_kill",
        "finished",
        "finished",
    ]
    assert [w["killed"] for w in snap["workers"]] == ["hard", "soft", None, None]
    assert sum(w["results"] for w in snap["workers"]) == 720
    assert [k["hard"] for k in snap["kills"]] == [True, False]
    assert st["kills_hard"] == 1 and st["kills_soft"] == 1 and st["worker_restarts"] == 0
    assert st["leases_reclaimed"] == 16 and st["leases_released"] == 16
    assert st["results_rejected"] == 1 and st["retried_results"] == 32
    assert snap["t0"] == T0 and snap["t1"] == recorded["end"]
    d = snap["deadline"]
    assert d["deadline_s"] == 120.0 and d["met"]
    assert d["left_s"] == pytest.approx(120 - (recorded["end"] - T0), abs=BATCH_S)
    se = snap["series"]
    assert (
        len(se["buckets"]) == len(se["results_per_s"]) == len(se["alive"]) == len(se["reclaimed"])
    )
    assert sum(se["results_per_s"]) * se["width_s"] == pytest.approx(720, abs=1)
    assert sum(se["reclaimed"]) == 16 and max(se["alive"]) == 2
    req = snap["requests"]
    assert req["total"] == 720 and req["matching"] == 720 and len(req["rows"]) == 200
    row = req["rows"][0]
    assert row["seq"] == 0 and row["state"] == "done" and row["worker"] == "w-first"
    assert row["attempts"] == 1 and row["tokens"] == 4


def test_snapshot_filters_and_sorts(recorded):
    job = JobDir(recorded["job"])
    s = job_snapshot(job, 2.0, q="r29", limit=50)["requests"]
    assert s["matching"] == 11 and all("r29" in r["id"] for r in s["rows"])  # r29, r290..r299
    s = job_snapshot(job, 2.0, q="ask 7 ", limit=50)["requests"]
    assert s["matching"] == 1 and s["rows"][0]["id"] == "r7"
    s = job_snapshot(job, 2.0, state="pending")["requests"]
    assert s["matching"] == 0 and s["rows"] == []
    s = job_snapshot(job, 2.0, sort="attempts", limit=5)["requests"]
    assert [r["attempts"] for r in s["rows"]] == [2] * 5
    assert "w-first" not in {r["worker"] for r in s["rows"]}
    s = job_snapshot(job, 2.0, sort="tokens", limit=5)["requests"]
    assert [r["tokens"] for r in s["rows"]] == [47] * 5


def test_page_inlines_and_escapes(recorded, tmp_path):
    out = tmp_path / "snap.html"
    payload = write_snapshot([JobDir(recorded["job"])], out, 2.0)
    text = out.read_text(encoding="utf-8")
    assert "/*__PRESAFE_DATA__*/null" not in text
    # a prompt containing a script tag cannot close the page's script block
    assert "</script> &" not in text and "<\\/script> &" in text
    assert payload["jobs"][0]["requests"]["embedded"] == 720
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
    assert snap["series"]["buckets"] == []


def fetch(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.status, r.headers.get("Content-Type", ""), r.read()


def test_server_serves_page_and_state(recorded, tmp_path):
    reqs = tmp_path / "r2.jsonl"
    write_requests(reqs, 20)
    other = tmp_path / "other"
    submit(reqs, other, name="other", owner="bob")
    server = UiServer([JobDir(recorded["job"]), JobDir(other)], 2.0, port=0)
    server.start()
    try:
        assert server.url.startswith("http://127.0.0.1:")
        code, ctype, body = fetch(server.url)
        assert code == 200 and ctype.startswith("text/html") and b"<title>presafe" in body
        code, ctype, body = fetch(server.url + "api/state?job=0&q=r1&limit=10")
        assert code == 200 and ctype.startswith("application/json")
        payload = json.loads(body)
        assert [j["name"] for j in payload["jobs"]] == ["ui-demo", "other"]
        first = payload["jobs"][0]["requests"]
        assert first["matching"] == 111 and len(first["rows"]) == 10  # r1, r10-19, r100-199
        assert payload["jobs"][1]["requests"]["rows"] == []
        assert payload["jobs"][1]["status"]["done"] == 0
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
        deadline = time.time() + 60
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


def test_status_html_and_ui_cli_errors(recorded, tmp_path):
    out = tmp_path / "page.html"
    assert main(["status", "--job", str(recorded["job"]), "--html", str(out)]) == 0
    assert out.exists() and "ui-demo" in out.read_text(encoding="utf-8")
    assert main(["ui", "--job", str(tmp_path / "missing")]) == 2
