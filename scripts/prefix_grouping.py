"""Prefix grouping on vLLM: the same job with requests grouped by shared prefix and in file order.

Generates requests that each start with one of ``--prefix-groups`` shared
system prompts of ``--prefix-chars`` characters, then runs the job twice
with the same workers and no kills: once leasing by prefix group (requests
with the same system prompt go to the same worker in runs, so vLLM's
prefix cache hits) and once in plain file order.

Example (GPU machine):

    python scripts/prefix_grouping.py --model Qwen/Qwen2.5-7B-Instruct --requests 2000 \\
        --workers 1 --prefix-groups 16 --prefix-chars 2048 --out results/prefix_grouping.json
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

from _common import (
    add_backend_args,
    backend_from_args,
    machine_info,
    markdown_table,
    presafe_main,
    write_json,
)

from presafe.cli import submit
from presafe.coordinator import Coordinator, RunConfig


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_backend_args(p)
    p.add_argument("--requests", type=int, default=2000)
    p.add_argument("--min-tokens", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--prefix-groups", type=int, default=16)
    p.add_argument("--prefix-chars", type=int, default=2048)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lease-s", type=float, default=120.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--price-per-gpu-hour", type=float, default=2.0)
    p.add_argument("--out", type=Path, default=Path("results/prefix_grouping.json"))
    p.add_argument("--work-dir", type=Path)
    args = p.parse_args()

    backend = backend_from_args(args)
    work = args.work_dir or Path(tempfile.mkdtemp(prefix="presafe-prefix-"))
    work.mkdir(parents=True, exist_ok=True)
    reqs = work / "requests.jsonl"
    rc = presafe_main(
        [
            "gen",
            "--count",
            str(args.requests),
            "--out",
            str(reqs),
            "--min-tokens",
            str(args.min_tokens),
            "--max-tokens",
            str(args.max_tokens),
            "--seed",
            str(args.seed),
            "--prefix-groups",
            str(args.prefix_groups),
            "--prefix-chars",
            str(args.prefix_chars),
        ]
    )
    if rc != 0:
        return rc

    rows = []
    for group_by in (f"prefix:{args.prefix_chars}", "none"):
        print(f"== group-by {group_by}", flush=True)
        job = work / group_by.replace(":", "_")
        submit(reqs, job, group_by=group_by)
        r = Coordinator(
            job,
            RunConfig(
                workers=args.workers,
                backend=backend,
                batch_size=args.batch_size,
                lease_s=args.lease_s,
                price_per_gpu_hour=args.price_per_gpu_hour,
            ),
        ).run()
        st = r.status
        rows.append(
            {
                "group_by": group_by,
                "finished": r.finished,
                "wall_s": r.wall_s,
                "tokens": st.tokens,
                "tokens_per_s": st.tokens_per_s,
                "billed_s": st.billed_s,
                "useful_s": st.useful_s,
                "cost": st.cost,
            }
        )

    config = {
        "backend": backend.name,
        "model": backend.model,
        "backend_opts": backend.extra,
        "requests": args.requests,
        "prefix_groups": args.prefix_groups,
        "prefix_chars": args.prefix_chars,
        "workers": args.workers,
        "batch_size": args.batch_size,
        "min_tokens": args.min_tokens,
        "max_tokens": args.max_tokens,
    }
    write_json(
        args.out,
        {"config": config, "machine": machine_info(), "rows": rows, "written_at": time.time()},
    )
    print(
        markdown_table(
            ["group-by", "time s", "tokens/s", "billed s", "useful s", "cost $"],
            [
                [
                    row["group_by"],
                    row["wall_s"],
                    row["tokens_per_s"],
                    row["billed_s"],
                    row["useful_s"],
                    f"{row['cost']:.3f}",
                ]
                for row in rows
            ],
        )
    )
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
