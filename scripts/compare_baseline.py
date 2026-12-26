"""Platform against the baseline under the same kill schedule, at several interruption rates.

For each mean time between kills, the same request file is run twice with
the same backend, batch size and chaos seed:

* baseline: one process, results held in memory, restarted from scratch
  after every kill (``presafe baseline``);
* platform: ``presafe run`` with the given number of workers, leases and
  per-request checkpoints.

Recorded per run: completion time, billed GPU seconds, useful seconds,
wasted seconds and share, kills, cost. The baseline can fail to finish
inside ``--timeout-s`` at high interruption rates; that is recorded as
``finished: false`` and the table shows the timeout.

Example (GPU machine):

    python scripts/compare_baseline.py --model Qwen/Qwen2.5-7B-Instruct \\
        --requests 2000 --chaos-mean-s none,600,180,60 --workers 1 \\
        --out results/baseline_comparison.json
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

from _common import (
    add_backend_args,
    backend_from_args,
    gen_requests,
    machine_info,
    markdown_table,
    parse_intervals,
    write_json,
)

from presafe.baseline import BaselineConfig, run_baseline
from presafe.chaos import ChaosConfig
from presafe.cli import submit
from presafe.coordinator import Coordinator, RunConfig


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_backend_args(p)
    p.add_argument("--requests", type=int, default=2000, help="requests to generate")
    p.add_argument("--min-tokens", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--workers", type=int, default=1, help="platform workers (baseline is always 1)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lease-s", type=float, default=60.0)
    p.add_argument("--grace-s", type=float, default=30.0)
    p.add_argument("--restart-delay-s", type=float, default=0.0)
    p.add_argument(
        "--chaos-mean-s",
        default="none,600,180,60",
        help="comma list of mean seconds between kills; 'none' for no kills",
    )
    p.add_argument("--chaos-hard-fraction", type=float, default=0.5)
    p.add_argument("--chaos-seed", type=int, default=0)
    p.add_argument("--timeout-s", type=float, default=3600.0, help="per run")
    p.add_argument("--price-per-gpu-hour", type=float, default=2.0)
    p.add_argument("--out", type=Path, default=Path("results/baseline_comparison.json"))
    p.add_argument("--work-dir", type=Path, help="where jobs are written (default: a temp dir)")
    args = p.parse_args()

    backend = backend_from_args(args)
    work = args.work_dir or Path(tempfile.mkdtemp(prefix="presafe-compare-"))
    work.mkdir(parents=True, exist_ok=True)
    reqs = work / "requests.jsonl"
    gen_requests(reqs, args.requests, args.min_tokens, args.max_tokens, args.chaos_seed)

    rows = []
    for mean in parse_intervals(args.chaos_mean_s):
        chaos = (
            None
            if mean is None
            else ChaosConfig(mean, hard_fraction=args.chaos_hard_fraction, seed=args.chaos_seed)
        )
        label = "none" if mean is None else f"{mean:g}"
        print(f"== mean time between kills: {label} s", flush=True)

        print("-- baseline", flush=True)
        b = run_baseline(
            reqs,
            work / f"baseline_{label}.jsonl",
            BaselineConfig(
                backend=backend,
                batch_size=args.batch_size,
                chaos=chaos,
                restart_delay_s=args.restart_delay_s,
                timeout_s=args.timeout_s,
                price_per_gpu_hour=args.price_per_gpu_hour,
                verbose=True,
            ),
        )
        print("-- platform", flush=True)
        job = work / f"platform_{label}"
        submit(reqs, job)
        r = Coordinator(
            job,
            RunConfig(
                workers=args.workers,
                backend=backend,
                batch_size=args.batch_size,
                lease_s=args.lease_s,
                chaos=chaos,
                restart_delay_s=args.restart_delay_s,
                grace_s=args.grace_s,
                price_per_gpu_hour=args.price_per_gpu_hour,
                timeout_s=args.timeout_s,
            ),
        ).run()
        st = r.status
        rows.append(
            {
                "chaos_mean_s": mean,
                "baseline": b.to_dict(),
                "platform": {
                    "finished": r.finished,
                    "wall_s": r.wall_s,
                    "kills": r.kills_soft + r.kills_hard,
                    "billed_s": st.billed_s,
                    "useful_s": st.useful_s,
                    "wasted_s": st.wasted_s,
                    "wasted_fraction": st.wasted_fraction,
                    "startup_s": st.startup_s,
                    "cost": st.cost,
                    "results_rejected": st.results_rejected,
                    "leases_reclaimed": st.leases_reclaimed,
                },
            }
        )
        print(flush=True)

    config = {
        "backend": backend.name,
        "model": backend.model,
        "backend_opts": backend.extra,
        "requests": args.requests,
        "min_tokens": args.min_tokens,
        "max_tokens": args.max_tokens,
        "workers": args.workers,
        "batch_size": args.batch_size,
        "lease_s": args.lease_s,
        "grace_s": args.grace_s,
        "restart_delay_s": args.restart_delay_s,
        "chaos_hard_fraction": args.chaos_hard_fraction,
        "chaos_seed": args.chaos_seed,
        "timeout_s": args.timeout_s,
        "price_per_gpu_hour": args.price_per_gpu_hour,
    }
    write_json(
        args.out,
        {"config": config, "machine": machine_info(), "rows": rows, "written_at": time.time()},
    )

    def wall(d: dict) -> str:
        return f"{d['wall_s']:.0f}" if d["finished"] else f"timeout {args.timeout_s:g}"

    table = markdown_table(
        [
            "mean s between kills",
            "baseline time s",
            "platform time s",
            "baseline wasted s",
            "platform wasted s",
            "baseline wasted %",
            "platform wasted %",
            "baseline kills",
            "platform kills",
            "baseline cost $",
            "platform cost $",
        ],
        [
            [
                "none" if row["chaos_mean_s"] is None else f"{row['chaos_mean_s']:g}",
                wall(row["baseline"]),
                wall(row["platform"]),
                row["baseline"]["wasted_s"],
                row["platform"]["wasted_s"],
                100 * row["baseline"]["wasted_fraction"],
                100 * row["platform"]["wasted_fraction"],
                row["baseline"]["kills"],
                row["platform"]["kills"],
                f"{row['baseline']['cost']:.3f}",
                f"{row['platform']['cost']:.3f}",
            ]
            for row in rows
        ],
    )
    print(table)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
