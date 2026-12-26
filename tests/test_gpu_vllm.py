"""End to end on a CUDA machine with vllm installed: run, kill, resume, export."""

import json

import pytest

from presafe.cli import main
from presafe.job import iter_results
from presafe.store import Store

pytestmark = pytest.mark.gpu

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def write_requests(path, n):
    with path.open("w", encoding="utf-8") as fh:
        for i in range(n):
            fh.write(
                json.dumps(
                    {"id": f"g{i}", "prompt": f"Write one sentence about {i}.", "max_tokens": 24}
                )
                + "\n"
            )


def test_vllm_job_with_chaos(tmp_path, capsys):
    pytest.importorskip("vllm")
    reqs = tmp_path / "r.jsonl"
    write_requests(reqs, 64)
    job = tmp_path / "job"
    rc = main(
        [
            "run",
            "--job",
            str(job),
            "--requests",
            str(reqs),
            "--workers",
            "1",
            "--backend",
            "vllm",
            "--model",
            MODEL,
            "--backend-opt",
            "gpu_memory_utilization=0.4",
            "--backend-opt",
            "max_model_len=512",
            "--batch-size",
            "8",
            "--lease-s",
            "60",
            "--chaos-mean-s",
            "20",
            "--chaos-max-kills",
            "1",
            "--grace-s",
            "30",
            "--json",
        ]
    )
    summary = json.loads(capsys.readouterr().out)
    assert rc == 0, summary
    assert summary["done"] == 64 and summary["results_rejected"] == 0
    assert main(["results", "--job", str(job)]) == 0
    rows = list(iter_results(job / "results.jsonl"))
    assert len(rows) == 64 and all(r["tokens"] > 0 and r["text"].strip() for r in rows)
    with Store(job / "state.sqlite") as s:
        assert s.result_count() == 64
