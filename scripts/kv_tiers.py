"""KV cache tiers on vLLM: GPU only, GPU + CPU (LMCache), GPU + CPU + disk (LMCache).

Generates prefix-grouped requests (shared system prompts), then runs the
job three times on one worker with one hard kill each. Compares throughput
and, above all, how long the replacement worker's first batch takes: with
a CPU or disk tier the prefix blocks the killed worker computed are still
there, so the replacement skips that prefill.

Example (GPU machine, LMCache installed):

    python scripts/kv_tiers.py --model Qwen/Qwen2.5-7B-Instruct --requests 2000 \\
        --prefix-groups 16 --prefix-chars 2048 --kv-cpu-gb 20 \\
        --kv-disk models/kv --kv-disk-gb 200 --out results/kv_tiers.json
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
    machine_info,
    markdown_table,
    presafe_main,
    write_json,
)
from _restart import run_with_one_kill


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
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lease-s", type=float, default=120.0)
    p.add_argument("--kill-after-s", type=float, default=240.0)
    p.add_argument("--kv-cpu-gb", type=float, default=20.0)
    p.add_argument("--kv-disk", type=Path, default=Path("models/kv"))
    p.add_argument("--kv-disk-gb", type=float, default=200.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results/kv_tiers.json"))
    p.add_argument("--work-dir", type=Path)
    args = p.parse_args()

    base = backend_from_args(args)
    work = args.work_dir or Path(tempfile.mkdtemp(prefix="presafe-kv-"))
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

    cpu = {"kv_cache": "lmcache", "kv_cpu_gb": str(args.kv_cpu_gb)}
    disk = {**cpu, "kv_disk": str(args.kv_disk), "kv_disk_gb": str(args.kv_disk_gb)}
    variants = {
        "gpu": base,
        "gpu+cpu": dataclasses.replace(base, extra={**base.extra, **cpu}),
        "gpu+cpu+disk": dataclasses.replace(base, extra={**base.extra, **disk}),
    }
    rows = []
    for name, backend in variants.items():
        print(f"== kv tiers {name}", flush=True)
        r = run_with_one_kill(
            reqs,
            work / name.replace("+", "_"),
            backend,
            batch_size=args.batch_size,
            lease_s=args.lease_s,
            kill_after_s=args.kill_after_s,
            group_by=f"prefix:{args.prefix_chars}",
        )
        rows.append({"kv_tiers": name, **r})
    gpu_only = rows[0].get("first_batch_s_after_restart")
    for row in rows:
        fb = row.get("first_batch_s_after_restart")
        row["prefill_s_saved_after_restart"] = (
            None if gpu_only is None or fb is None else gpu_only - fb
        )

    config = {
        "backend": base.name,
        "model": base.model,
        "backend_opts": base.extra,
        "requests": args.requests,
        "prefix_groups": args.prefix_groups,
        "prefix_chars": args.prefix_chars,
        "batch_size": args.batch_size,
        "kill_after_s": args.kill_after_s,
        "kv_cpu_gb": args.kv_cpu_gb,
        "kv_disk": str(args.kv_disk),
        "kv_disk_gb": args.kv_disk_gb,
    }
    write_json(
        args.out,
        {"config": config, "machine": machine_info(), "rows": rows, "written_at": time.time()},
    )
    print(
        markdown_table(
            ["kv tiers", "time s", "tokens/s", "first batch s after restart", "prefill s saved"],
            [
                [
                    r["kv_tiers"],
                    r["wall_s"],
                    r["tokens_per_s"],
                    r.get("first_batch_s_after_restart"),
                    r["prefill_s_saved_after_restart"],
                ]
                for r in rows
            ],
        )
    )
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
