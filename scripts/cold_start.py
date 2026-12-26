"""Cold start on vLLM: worker startup from the Hugging Face cache and from a tensorizer snapshot.

Runs the same small job ``--restarts`` times with one hard kill of its
single worker each, once loading weights the ordinary way and once from
the snapshot written by ``presafe snapshot``. Reports the mean startup
(process start to model loaded) over all worker processes and the time to
the first committed result.

Example (GPU machine):

    uv run presafe snapshot --model Qwen/Qwen2.5-7B-Instruct --out models/qwen7b-snap
    python scripts/cold_start.py --model Qwen/Qwen2.5-7B-Instruct \\
        --snapshot models/qwen7b-snap --restarts 4 --out results/cold_start.json
"""

from __future__ import annotations

import argparse
import dataclasses
import tempfile
import time
from pathlib import Path

from _common import (
    add_backend_args,
    backend_from_args,
    gen_requests,
    machine_info,
    markdown_table,
    write_json,
)
from _restart import run_with_one_kill


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_backend_args(p)
    p.add_argument("--snapshot", required=True, help="directory written by presafe snapshot")
    p.add_argument("--restarts", type=int, default=4, help="runs per row, one hard kill each")
    p.add_argument("--requests", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lease-s", type=float, default=120.0)
    p.add_argument("--kill-after-s", type=float, default=90.0, help="first kill, after startup")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results/cold_start.json"))
    p.add_argument("--work-dir", type=Path)
    args = p.parse_args()

    base = backend_from_args(args)
    work = args.work_dir or Path(tempfile.mkdtemp(prefix="presafe-cold-"))
    work.mkdir(parents=True, exist_ok=True)
    reqs = work / "requests.jsonl"
    gen_requests(reqs, args.requests, 16, 64, args.seed)

    variants = {
        "hf_cache": base,
        "snapshot": dataclasses.replace(base, extra={**base.extra, "snapshot": args.snapshot}),
    }
    rows = []
    for name, backend in variants.items():
        startups: list[float] = []
        firsts: list[float] = []
        runs = []
        for i in range(args.restarts):
            print(f"== {name} run {i + 1}/{args.restarts}", flush=True)
            r = run_with_one_kill(
                reqs,
                work / f"{name}_{i}",
                backend,
                batch_size=args.batch_size,
                lease_s=args.lease_s,
                kill_after_s=args.kill_after_s,
            )
            runs.append(r)
            startups += r["startup_s_each"]
            if r["first_result_s"] is not None:
                firsts.append(r["first_result_s"])
        rows.append(
            {
                "weights_from": name,
                "startup_s_mean": sum(startups) / len(startups) if startups else None,
                "startup_samples": len(startups),
                "first_result_s_mean": sum(firsts) / len(firsts) if firsts else None,
                "runs": runs,
            }
        )

    config = {
        "backend": base.name,
        "model": base.model,
        "backend_opts": base.extra,
        "snapshot": args.snapshot,
        "restarts": args.restarts,
        "requests": args.requests,
        "batch_size": args.batch_size,
        "kill_after_s": args.kill_after_s,
    }
    write_json(
        args.out,
        {"config": config, "machine": machine_info(), "rows": rows, "written_at": time.time()},
    )
    print(
        markdown_table(
            ["weights from", "worker startup s (mean)", "startups", "first result s"],
            [
                [
                    r["weights_from"],
                    r["startup_s_mean"],
                    r["startup_samples"],
                    r["first_result_s_mean"],
                ]
                for r in rows
            ],
        )
    )
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
