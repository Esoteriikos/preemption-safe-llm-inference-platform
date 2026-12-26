import time

import pytest

from presafe.backends.base import BackendConfig, make_backend, never_stop
from presafe.job import Request
from tests.double import DOUBLE, StepBackend, double_config, expected_result, planned_length


def reqs(n, max_tokens=8):
    return [Request(id=f"r{i}", prompt=f"p{i}", max_tokens=max_tokens) for i in range(n)]


def test_double_is_deterministic_and_matches_expected():
    b = make_backend(double_config())
    assert isinstance(b, StepBackend)
    b.load()
    out = {r.id: r for r in b.generate(reqs(20), never_stop)}
    assert set(out) == {r.id for r in reqs(20)}
    for r in reqs(20):
        exp = expected_result(0, r)
        got = out[r.id]
        assert (got.text, got.tokens, got.finish_reason) == (
            exp.text,
            exp.tokens,
            exp.finish_reason,
        )
        assert 1 <= got.tokens <= 8
    reasons = {o.finish_reason for o in out.values()}
    assert reasons == {"eos", "length"}  # mixed lengths in a batch


def test_double_seed_changes_output():
    r = reqs(1)[0]
    assert expected_result(0, r).text != expected_result(1, r).text
    assert planned_length(0, r) <= r.max_tokens


def test_double_step_time_and_compute_attribution():
    b = make_backend(double_config(per_token_s=0.005))
    rs = reqs(4, max_tokens=5)
    t0 = time.perf_counter()
    out = list(b.generate(rs, never_stop))
    wall = time.perf_counter() - t0
    steps = max(planned_length(0, r) for r in rs)
    assert wall >= steps * 0.005 * 0.9
    # the batch's wall time is split across sequences: the sum is the wall time
    assert abs(sum(o.compute_s for o in out) - wall) < 0.05


def test_double_stops_between_steps_and_skips_unfinished():
    b = make_backend(double_config(per_token_s=0.001))
    rs = reqs(8, max_tokens=40)
    calls = {"n": 0}

    def stop_after_three():
        calls["n"] += 1
        return calls["n"] > 3

    out = list(b.generate(rs, stop_after_three))
    assert len(out) < len(rs)
    assert all(o.tokens <= 3 for o in out)


def test_unknown_backend():
    with pytest.raises(ValueError, match="unknown backend"):
        make_backend(BackendConfig(name="nope"))


def test_import_path_backend_errors():
    with pytest.raises(ValueError, match="cannot import"):
        make_backend(BackendConfig(name="tests.double:Missing"))
    with pytest.raises(ValueError, match="not a Backend"):
        make_backend(BackendConfig(name="tests.double:WORDS"))


def test_backend_opt_casts_cli_strings():
    cfg = BackendConfig(name=DOUBLE, extra={"per_token_s": "0.25", "seed": "3", "flag": "yes"})
    assert cfg.opt("per_token_s", 0.0) == 0.25 and cfg.opt("seed", 0) == 3
    assert cfg.opt("flag", False) is True and cfg.opt("missing", "x") == "x"
    assert cfg.to_args() == [
        "--backend",
        DOUBLE,
        "--backend-opt",
        "per_token_s=0.25",
        "--backend-opt",
        "seed=3",
        "--backend-opt",
        "flag=yes",
    ]


def test_vllm_backend_needs_model():
    with pytest.raises(ValueError, match="--model"):
        make_backend(BackendConfig(name="vllm"))
