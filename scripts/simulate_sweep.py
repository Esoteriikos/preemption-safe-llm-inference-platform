"""Predicted time, waste and cost against the interruption rate, platform against the plain
batch run, from the interruption simulator. Runs on any machine; no GPU involved.

The workload is stated in the output: requests, tokens per request, workers,
batch size, decode step, prefill, model load time, lease, and the kill mix.
Set the step, prefill and load times from a measured run of your own model
(``presafe status`` prints startup; tokens/s gives the step) to predict a
job before buying the GPU hours.

    python scripts/simulate_sweep.py --out results/simulator_sweep.json
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from _common import machine_info, markdown_table, parse_intervals, write_json

from presafe.chaos import ChaosConfig
from presafe.simulate import SimConfig, sweep_mean_interval


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--requests", type=int, default=10000)
    p.add_argument("--mean-tokens", type=int, default=128)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lease-s", type=float, default=60.0)
    p.add_argument("--per-token-s", type=float, default=0.03, help="one decode step, batch 16")
    p.add_argument("--prefill-s", type=float, default=0.05, help="per request")
    p.add_argument("--startup-s", type=float, default=90.0, help="model load")
    p.add_argument("--hard-fraction", type=float, default=0.5)
    p.add_argument("--restart-delay-s", type=float, default=0.0)
    p.add_argument("--price-per-gpu-hour", type=float, default=2.0)
    p.add_argument("--timeout-s", type=float, default=4 * 3600.0)
    p.add_argument("--intervals", default="none,600,180,60")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--out", type=Path, default=Path("results/simulator_sweep.json"))
    args = p.parse_args()

    cfg = SimConfig(
        lengths=[args.mean_tokens] * args.requests,
        workers=args.workers,
        batch_size=args.batch_size,
        lease_s=args.lease_s,
        per_token_s=args.per_token_s,
        prefill_s=args.prefill_s,
        startup_s=args.startup_s,
        chaos=ChaosConfig(mean_interval_s=600.0, hard_fraction=args.hard_fraction),
        restart_delay_s=args.restart_delay_s,
        price_per_gpu_hour=args.price_per_gpu_hour,
        timeout_s=args.timeout_s,
    )
    t0 = time.perf_counter()
    rows = sweep_mean_interval(cfg, parse_intervals(args.intervals), seeds=args.seeds)
    elapsed = time.perf_counter() - t0
    write_json(
        args.out,
        {
            "config": {**cfg.params(), "hard_fraction": args.hard_fraction, "seeds": args.seeds},
            "machine": machine_info(),
            "rows": rows,
            "sweep_s": elapsed,
            "written_at": time.time(),
        },
    )
    table = []
    for r in rows:
        unfinished = r["runs"] - r["baseline_finished"]
        table.append(
            [
                "none" if r["mean_interval_s"] is None else f"{r['mean_interval_s']:g}",
                f"{r['wall_s']:.0f}",
                f"{r['baseline_wall_s']:.0f}"
                if not unfinished
                else f"unfinished ({unfinished}/{r['runs']})",
                f"{r['wasted_fraction'] * 100:.1f}",
                f"{r['baseline_wasted_fraction'] * 100:.1f}",
                f"{r['cost']:.2f}",
                f"{r['baseline_cost']:.2f}",
                f"{r['kills']:.1f}",
            ]
        )
    print(
        markdown_table(
            [
                "mean s between kills",
                "platform time s",
                "baseline time s",
                "platform wasted %",
                "baseline wasted %",
                "platform cost $",
                "baseline cost $",
                "kills",
            ],
            table,
        )
    )
    print(f"\n{len(rows)} points x {args.seeds} seeds in {elapsed:.0f}s; wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
