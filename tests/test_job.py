import json

import pytest

from presafe.job import JobError, Request, Result, read_requests, write_jsonl


def test_parse_minimal_request():
    req = Request.from_line('{"id": "a", "prompt": "hi"}', 1)
    assert req == Request(id="a", prompt="hi", max_tokens=64, params={})


def test_extra_keys_become_params():
    req = Request.from_line('{"id":"a","prompt":"p","max_tokens":8,"temperature":0.5}', 1)
    assert req.params == {"temperature": 0.5}
    assert json.loads(req.to_line()) == {
        "id": "a",
        "prompt": "p",
        "max_tokens": 8,
        "temperature": 0.5,
    }


@pytest.mark.parametrize(
    "line",
    [
        "not json",
        "[1]",
        '{"prompt": "p"}',
        '{"id": "", "prompt": "p"}',
        '{"id": "a"}',
        '{"id": "a", "prompt": "p", "max_tokens": 0}',
        '{"id": "a", "prompt": "p", "max_tokens": true}',
        '{"id": "a", "prompt": "p", "max_tokens": "8"}',
    ],
)
def test_bad_lines_raise(line):
    with pytest.raises(JobError):
        Request.from_line(line, 3)


def test_read_requests_rejects_duplicate_ids(tmp_path):
    f = tmp_path / "r.jsonl"
    f.write_text('{"id":"a","prompt":"p"}\n\n{"id":"a","prompt":"q"}\n')
    with pytest.raises(JobError, match="duplicate id"):
        read_requests(f)


def test_read_requests_rejects_empty(tmp_path):
    f = tmp_path / "r.jsonl"
    f.write_text("\n\n")
    with pytest.raises(JobError, match="no requests"):
        read_requests(f)


def test_write_jsonl_is_atomic(tmp_path):
    out = tmp_path / "results.jsonl"
    n = write_jsonl(
        out,
        (Result(id=str(i), text="t", tokens=1, finish_reason="eos").to_line() for i in range(3)),
    )
    assert n == 3
    assert not (tmp_path / "results.jsonl.tmp").exists()
    assert [json.loads(line)["id"] for line in out.read_text().splitlines()] == ["0", "1", "2"]


def test_group_key_policies():
    from presafe.job import group_key

    r = Request(id="a", prompt="SYSTEM: be brief\nuser: hi", max_tokens=4, params={"tenant": "t1"})
    assert group_key(r, "prefix:6") == "SYSTEM"
    assert group_key(r, "prefix:1000") == r.prompt
    assert group_key(r, "field:tenant") == "t1"
    assert group_key(r, "field:missing") == ""
    assert group_key(r, "none") == ""
    for bad in ("prefix:0", "field:", "shape"):
        with pytest.raises(JobError):
            group_key(r, bad)
