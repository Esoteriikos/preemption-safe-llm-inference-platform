"""The browser test: open the dashboard, do the main thing, check for console errors.

Needs the ``browser`` dependency group and a Chromium from ``playwright install
chromium``; skipped otherwise.
"""

import json

import pytest

from presafe.chaos import TraceKill
from presafe.cli import submit
from presafe.coordinator import Coordinator, RunConfig
from presafe.job import JobDir
from presafe.ui import UiServer, write_snapshot
from tests.double import double_config

playwright = pytest.importorskip("playwright.sync_api")
pytestmark = pytest.mark.browser


@pytest.fixture(scope="module")
def job(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("browser")
    reqs = tmp / "r.jsonl"
    with reqs.open("w", encoding="utf-8") as fh:
        for i in range(240):
            fh.write(
                json.dumps({"id": f"b{i}", "prompt": f"browser prompt {i}", "max_tokens": 12})
                + "\n"
            )
    job = tmp / "job"
    submit(reqs, job, name="browser-demo", owner="ann", budget_usd=3.0)
    r = Coordinator(
        job,
        RunConfig(
            workers=2,
            backend=double_config(per_token_s=0.005, startup_s=0.1),
            batch_size=16,
            lease_s=2.0,
            grace_s=1.0,
            chaos_trace=[TraceKill(0.5, True), TraceKill(1.2, False)],
        ),
    ).run()
    assert r.finished
    return job


@pytest.fixture(scope="module")
def browser():
    try:
        with playwright.sync_playwright() as p:
            try:
                b = p.chromium.launch()
            except Exception as exc:  # no browser binary installed
                pytest.skip(f"chromium not available: {exc}")
            yield b
            b.close()
    except Exception as exc:
        pytest.skip(f"playwright not usable: {exc}")


def collect_errors(page):
    errors = []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    return errors


def test_live_page_search_timeline_and_no_console_errors(job, browser):
    server = UiServer([JobDir(job)], 2.0, port=0)
    server.start()
    try:
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        errors = collect_errors(page)
        page.goto(server.url)
        page.wait_for_selector("#requests table")
        assert page.locator("#title").inner_text() == "browser-demo"
        assert page.locator("#state").inner_text() == "finished"
        assert "test engine" in page.locator("#engine").inner_text()
        # the main question: done, cost against budget, timeline of every worker with kills
        assert "240 of 240 done" in page.locator("#progress").inner_text()
        assert "of budget spent" in page.locator("#cost").inner_text()
        marks = page.locator("#timeline svg text.mark").all_text_contents()
        assert "H" in marks or "S" in marks, marks
        assert page.locator("#timeline svg g[tabindex]").count() >= 3
        # hovering a worker shows its exact times
        page.locator("#timeline svg g[tabindex]").first.hover()
        assert "started" in page.locator("#detail").inner_text()
        # search narrows the request list and the link carries the view
        page.fill("#q", "b23")
        page.wait_for_function("document.querySelectorAll('#requests tbody tr').length === 11")
        assert "11 matching" in page.locator("#reqcount").inner_text()
        assert "q=b23" in page.url or "q=b23" in page.locator("#link").get_attribute("href")
        page.select_option("#fstate", "pending")
        page.wait_for_selector("#requests .empty")
        # keyboard: the search box, then the state filter, are reachable by Tab
        page.focus("#q")
        page.keyboard.press("Tab")
        assert page.evaluate("document.activeElement.id") == "fstate"
        assert errors == [], errors
    finally:
        server.stop()


def test_snapshot_file_opens_and_filters_client_side(job, browser, tmp_path):
    out = tmp_path / "snap.html"
    write_snapshot([JobDir(job)], out, 2.0)
    page = browser.new_page(viewport={"width": 390, "height": 800})  # a phone
    errors = collect_errors(page)
    page.goto(out.resolve().as_uri())
    page.wait_for_selector("#requests table")
    assert "snapshot of a recorded run" in page.locator("#source").inner_text()
    page.fill("#q", "prompt 1")
    page.wait_for_function("document.querySelectorAll('#requests tbody tr').length === 111")
    page.select_option("#sort", "attempts")
    first = page.locator("#requests tbody tr td:nth-child(4)").first.inner_text()
    assert int(first) >= 1
    assert page.evaluate("document.documentElement.scrollWidth <= 390 + 1")
    assert errors == [], errors
