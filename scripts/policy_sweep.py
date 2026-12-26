"""Checkpoint policy sweep: batch size and lease length against wasted work and overhead.

Under one fixed kill schedule, runs the platform once per setting:

* batch sizes from ``--batch-sizes`` with the lease fixed at ``--lease-s``;
* lease lengths from ``--leases`` with the batch size fixed at ``--batch-size``;
* each batch size once more with chaos off, to show the overhead a smaller
  checkpoint unit costs when nothing goes wrong.

Example (GPU machine):

    python scripts/policy_sweep.py --model Qwen/Qwen2.5-7B-Instruct --requests 2000 \\
        --workers 2 --chaos-mean-s 120 --batch-sizes 4,16,64 --leases 15,60,240 \\
        --out results/policy_sweep.json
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
    write_json,
)

from presafe.chaos import ChaosConfig
from presafe.cli import submit
from presafe.coordinator import Coordinator, RunConfig


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_backend_args(p)
    p.add_argument("--requests", type=int, default=2000)
    p.add_argument("--min-tokens", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--batch-sizes", default="4,16,64")
    p.add_argument("--leases", default="15,60,240")
    p.add_argument("--batch-size", type=int, default=16, help="fixed batch for the lease sweep")
    p.add_argument("--lease-s", type=float, default=60.0, help="fixed lease for the batch sweep")
    p.add_argument("--grace-s", type=float, default=30.0)
    p.add_argument("--restart-delay-s", type=float, default=0.0)
    p.add_argument("--chaos-mean-s", type=float, default=120.0)
    p.add_argument("--chaos-hard-fraction", type=float, default=0.5)
    p.add_argument("--chaos-seed", type=int, default=0)
    p.add_argument("--timeout-s", type=float, default=3600.0)
    p.add_argument("--price-per-gpu-hour", type=float, default=2.0)
    p.add_argument("--out", type=Path, default=Path("results/policy_sweep.json"))
    p.add_argument("--work-dir", type=Path)
    args = p.parse_args()

    backend = backend_from_args(args)
    work = args.work_dir or Path(tempfile.mkdtemp(prefix="presafe-policy-"))
    work.mkdir(parents=True, exist_ok=True)
    reqs = work / "requests.jsonl"
    gen_requests(reqs, args.requests, args.min_tokens, args.max_tokens, args.chaos_seed)
    chaos = ChaosConfig(
        args.chaos_mean_s, hard_fraction=args.chaos_hard_fraction, seed=args.chaos_seed
    )

    settings: list[tuple[str, int, float, ChaosConfig | None]] = []
    for b in (int(x) for x in args.batch_sizes.split(",")):
        settings.append(("batch", b, args.lease_s, chaos))
    for lease in (float(x) for x in args.leases.split(",")):
        settings.append(("lease", args.batch_size, lease, chaos))
    for b in (int(x) for x in args.batch_sizes.split(",")):
        settings.append(("no-chaos", b, args.lease_s, None))

    rows = []
    for sweep, batch, lease, ch in settings:
        label = f"{sweep}_b{batch}_l{lease:g}"
        print(
            f"== {sweep}: batch {batch}, lease {lease:g}s, chaos {'on' if ch else 'off'}",
            flush=True,
        )
        job = work / label
        submit(reqs, job)
        r = Coordinator(
            job,
            RunConfig(
                workers=args.workers,
                backend=backend,
                batch_size=batch,
                lease_s=lease,
                chaos=ch,
                restart_delay_s=args.restart_delay_s,
                grace_s=args.grace_s,
                price_per_gpu_hour=args.price_per_gpu_hour,
                timeout_s=args.timeout_s,
            ),
        ).run()
        st = r.status
        rows.append(
            {
                "sweep": sweep,
                "batch_size": batch,
                "lease_s": lease,
                "chaos": ch is not None,
                "finished": r.finished,
                "wall_s": r.wall_s,
                "kills": r.kills_soft + r.kills_hard,
                "billed_s": st.billed_s,
                "useful_s": st.useful_s,
                "wasted_s": st.wasted_s,
                "wasted_fraction": st.wasted_fraction,
                "startup_s": st.startup_s,
                "leases_reclaimed": st.leases_reclaimed,
                "results_rejected": st.results_rejected,
                "retried_results": st.retried_results,
                "cost": st.cost,
            }
        )

    config = {
        "backend": backend.name,
        "model": backend.model,
        "backend_opts": backend.extra,
        "requests": args.requests,
        "min_tokens": args.min_tokens,
        "max_tokens": args.max_tokens,
        "workers": args.workers,
        "grace_s": args.grace_s,
        "restart_delay_s": args.restart_delay_s,
        "chaos_mean_s": args.chaos_mean_s,
        "chaos_hard_fraction": args.chaos_hard_fraction,
        "chaos_seed": args.chaos_seed,
        "price_per_gpu_hour": args.price_per_gpu_hour,
    }
    write_json(
        args.out,
        {"config": config, "machine": machine_info(), "rows": rows, "written_at": time.time()},
    )
    print(
        markdown_table(
            [
                "sweep",
                "batch",
                "lease s",
                "chaos",
                "time s",
                "kills",
                "wasted s",
                "wasted %",
                "leases reclaimed",
                "results retried",
                "cost $",
            ],
            [
                [
                    row["sweep"],
                    row["batch_size"],
                    f"{row['lease_s']:g}",
                    "on" if row["chaos"] else "off",
                    row["wall_s"] if row["finished"] else f"timeout {args.timeout_s:g}",
                    row["kills"],
                    row["wasted_s"],
                    100 * row["wasted_fraction"],
                    row["leases_reclaimed"],
                    row["retried_results"],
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
