"""The browser test: open the dashboard, do the main thing, check for console errors.

Needs the ``browser`` dependency group and a Chromium from ``playwright install
chromium``; skipped otherwise. It opens a recorded job (``tests/recorded.py``),
so the workers, kills and request counts it checks are fixed.
"""

import pytest

from presafe.cli import submit
from presafe.job import JobDir
from presafe.ui import UiServer, write_snapshot
from tests.recorded import PLAN, record_job, write_requests

playwright = pytest.importorskip("playwright.sync_api")
pytestmark = pytest.mark.browser


@pytest.fixture(scope="module")
def jobs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("browser")
    facts = record_job(tmp, "browser-demo", owner="ann", budget_usd=3.0)
    reqs = tmp / "other.jsonl"
    write_requests(reqs, 30, prefix="o")
    submit(reqs, tmp / "other", name="other", owner="bob", weight=1.0)
    return [JobDir(facts["job"]), JobDir(tmp / "other")]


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


def test_live_page_search_timeline_and_no_console_errors(jobs, browser):
    server = UiServer(jobs, 2.0, port=0)
    server.start()
    try:
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        errors = collect_errors(page)
        page.goto(server.url)
        page.wait_for_selector("#requests table")
        assert page.locator("#title").inner_text() == "browser-demo"
        assert page.locator("#state").inner_text() == "finished"
        assert "test engine" in page.locator("#engine").inner_text()
        # the main question: done, time against the deadline, cost against the budget
        assert "720 of 720 done" in page.locator("#progress").inner_text()
        assert "to spare" in page.locator("#time").inner_text()
        assert "of budget spent" in page.locator("#cost").inner_text()
        # the timeline shows every worker, with the hard and the soft kill told apart
        assert page.locator("#timeline svg g[tabindex]").count() == len(PLAN)
        marks = page.locator("#timeline svg text.mark").all_text_contents()
        assert sorted(marks) == ["F", "F", "H", "S"], marks
        page.locator("#timeline svg g[tabindex]").first.hover()
        assert "hard kill" in page.locator("#detail").inner_text()
        # both jobs sharing the fleet, with owner and weight
        rows = page.locator("#fleet tbody tr")
        assert rows.count() == 2 and "ann" in rows.nth(0).inner_text()
        assert "bob" in rows.nth(1).inner_text()
        # search narrows the request list and the link carries the view
        page.fill("#q", "r23")
        page.wait_for_function("document.querySelectorAll('#requests tbody tr').length === 11")
        assert "11 matching" in page.locator("#reqcount").inner_text()
        assert "q=r23" in page.locator("#link").get_attribute("href")
        page.select_option("#fstate", "pending")
        page.wait_for_selector("#requests .empty")
        # keyboard: the search box, then the state filter, are reachable by Tab
        page.focus("#q")
        page.keyboard.press("Tab")
        assert page.evaluate("document.activeElement.id") == "fstate"
        # switching to the other job
        page.locator("#fleet button[data-job='1']").click()
        page.wait_for_function("document.getElementById('title').textContent === 'other'")
        assert "0 of 30 done" in page.locator("#progress").inner_text()
        assert errors == [], errors
    finally:
        server.stop()


def test_snapshot_file_opens_and_filters_client_side(jobs, browser, tmp_path):
    out = tmp_path / "snap.html"
    write_snapshot(jobs, out, 2.0)
    page = browser.new_page(viewport={"width": 390, "height": 800})  # a phone
    errors = collect_errors(page)
    page.goto(out.resolve().as_uri())
    page.wait_for_selector("#requests table")
    assert "snapshot of a recorded run" in page.locator("#source").inner_text()
    page.fill("#q", "ask 29")  # 29 and 290-299; the hard-killed worker's batch covers 288-303
    page.wait_for_function("document.querySelectorAll('#requests tbody tr').length === 11")
    page.select_option("#sort", "attempts")
    page.wait_for_function(
        "document.querySelector('#requests tbody tr td:nth-child(4)').textContent === '2'"
    )
    assert page.evaluate("document.documentElement.scrollWidth <= 390 + 1")
    assert errors == [], errors
