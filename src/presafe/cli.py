"""Command line entry point: ``presafe <command>``."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

from . import __version__
from .backends.base import BackendConfig
from .chaos import ChaosConfig, TraceKill, read_trace, write_trace
from .coordinator import Coordinator, RunConfig
from .job import (
    DEFAULT_GROUP_BY,
    JobDir,
    JobError,
    Request,
    group_key,
    new_meta,
    read_requests,
    write_jsonl,
)
from .pools import PoolError, PoolEstimate, format_plan, parse_pool_spec, plan
from .status import compute_status, format_status
from .store import Store


def add_backend_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("backend")
    g.add_argument(
        "--backend",
        default="vllm",
        help="vllm (in-process vllm.LLM, default) or vllm-server (OpenAI-compatible endpoint)",
    )
    g.add_argument("--model", help="model name or path")
    g.add_argument(
        "--backend-opt",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="backend option, repeatable: gpu_memory_utilization, max_model_len,"
        " tensor_parallel_size, dtype (vllm); url, api_key, timeout_s (vllm-server)",
    )


def add_worker_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("worker")
    g.add_argument("--batch-size", type=int, default=16, help="requests per lease (default 16)")
    g.add_argument(
        "--lease-s", type=float, default=30.0, help="lease length in seconds (default 30)"
    )
    g.add_argument(
        "--max-batch-s",
        type=float,
        help="stop renewing the leases of a batch that runs longer than this, so a hung"
        " engine gives its requests up (default 20 leases)",
    )


def add_run_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("run")
    g.add_argument("--workers", type=int, default=2, help="worker processes to keep alive")
    g.add_argument(
        "--chaos-mean-s",
        type=float,
        help="kill a random worker every N seconds on average (Poisson); off by default",
    )
    g.add_argument(
        "--chaos-hard-fraction",
        type=float,
        default=0.5,
        help="share of kills that are hard (no notice), default 0.5",
    )
    g.add_argument("--chaos-seed", type=int, default=0)
    g.add_argument("--chaos-max-kills", type=int, help="stop injecting after this many kills")
    g.add_argument(
        "--chaos-trace",
        metavar="CSV",
        help="replay recorded kills (t_s,kind[,pool]) instead of a random schedule;"
        " presafe trace writes one from a finished job",
    )
    g.add_argument(
        "--restart-delay-s",
        type=float,
        default=0.0,
        help="seconds until a replacement worker starts after one exits",
    )
    g.add_argument(
        "--grace-s", type=float, default=5.0, help="seconds between a soft kill and the hard kill"
    )
    g.add_argument("--price-per-gpu-hour", type=float, default=2.0, help="for the cost view")
    g.add_argument(
        "--pool",
        action="append",
        default=[],
        metavar="SPEC",
        help="a worker pool, repeatable: NAME:workers=N,price=P,max_workers=M,chaos_mean_s=S,"
        "rate=R,waste=W,model=...,backend=...,opt.KEY=VALUE; without --pool one pool is"
        " made from --workers, --price-per-gpu-hour and the backend options",
    )
    g.add_argument(
        "--deadline-s",
        type=float,
        help="finish within this many seconds: pool sizes are re-planned from measured"
        " throughput every --replan-s seconds",
    )
    g.add_argument("--replan-s", type=float, default=30.0)
    g.add_argument("--timeout-s", type=float, help="give up after this many seconds")
    g.add_argument("--verbose", action="store_true", help="show worker and coordinator logs")
    g.add_argument("--json", action="store_true", help="print the summary as JSON")


def backend_from_args(args: argparse.Namespace) -> BackendConfig:
    extra = {}
    for opt in args.backend_opt:
        if "=" not in opt:
            raise SystemExit(f"--backend-opt expects KEY=VALUE, got {opt!r}")
        k, v = opt.split("=", 1)
        extra[k] = v
    return BackendConfig(name=args.backend, model=args.model, extra=extra)


def pools_from_args(args: argparse.Namespace, backend: BackendConfig) -> list:
    try:
        return [
            parse_pool_spec(spec, backend, args.price_per_gpu_hour, args.chaos_seed)
            for spec in args.pool
        ]
    except PoolError as exc:
        raise JobError(str(exc)) from None


def trace_from_args(args: argparse.Namespace) -> list[TraceKill]:
    if not getattr(args, "chaos_trace", None):
        return []
    try:
        return read_trace(args.chaos_trace)
    except (OSError, ValueError) as exc:
        raise JobError(str(exc)) from None


def run_config_from_args(args: argparse.Namespace) -> RunConfig:
    chaos = None
    if args.chaos_mean_s is not None:
        chaos = ChaosConfig(
            mean_interval_s=args.chaos_mean_s,
            hard_fraction=args.chaos_hard_fraction,
            seed=args.chaos_seed,
            max_kills=args.chaos_max_kills,
        )
    backend = backend_from_args(args)
    return RunConfig(
        workers=args.workers,
        backend=backend,
        pools=pools_from_args(args, backend),
        chaos_trace=trace_from_args(args),
        chaos_seed=args.chaos_seed,
        max_batch_s=args.max_batch_s,
        deadline_s=args.deadline_s,
        replan_s=args.replan_s,
        batch_size=args.batch_size,
        lease_s=args.lease_s,
        chaos=chaos,
        restart_delay_s=args.restart_delay_s,
        grace_s=args.grace_s,
        price_per_gpu_hour=args.price_per_gpu_hour,
        timeout_s=args.timeout_s,
        quiet_workers=not args.verbose,
        verbose=args.verbose,
    )


# ---- commands ---------------------------------------------------------------------


def submit(
    requests_path: Path,
    job_path: Path,
    name: str | None = None,
    group_by: str = DEFAULT_GROUP_BY,
    owner: str = "",
    weight: float = 1.0,
    budget_usd: float | None = None,
) -> int:
    """Create a job directory from a request file. Returns the request count."""
    job = JobDir(job_path)
    if job.exists():
        raise JobError(f"{job_path} already holds a job; choose another directory or resume it")
    requests = read_requests(requests_path)
    for r in requests[:1]:
        group_key(r, group_by)  # validates the policy before anything is written
    job.root.mkdir(parents=True, exist_ok=True)
    write_jsonl(job.requests_file, (r.to_line() for r in requests))
    with Store(job.state_file) as store:
        store.load_requests(requests, group_by)
    job.write_meta(
        new_meta(
            name or job_path.name,
            requests_path,
            requests,
            group_by,
            owner=owner,
            weight=weight,
            budget_usd=budget_usd,
        )
    )
    return len(requests)


def add_owner_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("owner")
    g.add_argument("--owner", default="", help="who the job belongs to (for presafe fleet)")
    g.add_argument("--weight", type=float, default=1.0, help="fair share weight in a fleet")
    g.add_argument(
        "--budget-usd", type=float, help="stop the job's workers once its GPU spend reaches this"
    )


def add_group_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--group-by",
        default=DEFAULT_GROUP_BY,
        help="lease requests that share a key to the same worker: prefix:N (first N prompt"
        f" characters), field:NAME (a request parameter) or none; default {DEFAULT_GROUP_BY}",
    )


def cmd_submit(args: argparse.Namespace) -> int:
    n = submit(
        Path(args.requests),
        Path(args.job),
        args.name,
        args.group_by,
        owner=args.owner,
        weight=args.weight,
        budget_usd=args.budget_usd,
    )
    print(f"submitted {n} requests to {args.job}")
    return 0


def cmd_run(args: argparse.Namespace, *, resume: bool = False) -> int:
    job = JobDir(Path(args.job))
    if not job.exists():
        if resume or not getattr(args, "requests", None):
            raise JobError(f"{args.job} is not a job directory; submit first or pass --requests")
        n = submit(
            Path(args.requests),
            job.root,
            group_by=args.group_by,
            owner=args.owner,
            weight=args.weight,
            budget_usd=args.budget_usd,
        )
        if not args.json:
            print(f"submitted {n} requests to {args.job}", flush=True)
    cfg = run_config_from_args(args)
    result = Coordinator(job.root, cfg).run()
    meta = job.read_meta()
    if args.json:
        print(json.dumps(result.to_dict(), indent=1))
    else:
        print(format_status(result.status, meta["name"]))
        if result.finished:
            print(f"finished in {result.wall_s:.1f}s; results: presafe results --job {args.job}")
        elif result.timed_out:
            print(f"timed out after {result.wall_s:.1f}s; resume: presafe resume --job {args.job}")
        elif result.interrupted:
            print(
                f"interrupted after {result.wall_s:.1f}s; resume: presafe resume --job {args.job}"
            )
    if result.finished:
        return 0
    return 130 if result.interrupted else 3


def cmd_status(args: argparse.Namespace) -> int:
    job = JobDir(Path(args.job))
    meta = job.read_meta()
    while True:
        now = time.time()
        with Store(job.state_file) as store:
            st = compute_status(store, args.price_per_gpu_hour, now=now)
        if args.html:
            from .ui import write_snapshot

            write_snapshot([job], Path(args.html), args.price_per_gpu_hour)
        if args.json:
            print(json.dumps(st.to_dict(), indent=1))
        else:
            if args.watch:
                print("\033[2J\033[H", end="")
            print(format_status(st, meta["name"], meta), flush=True)
            if args.html and not args.watch:
                print(f"wrote {args.html}")
        if not args.watch or st.finished:
            return 0
        time.sleep(args.watch)


def cmd_ui(args: argparse.Namespace) -> int:
    from .ui import screenshot, serve

    jobs = []
    for j in args.job:
        job = JobDir(Path(j))
        if not job.exists():
            raise JobError(f"{j} is not a job directory")
        jobs.append(job)
    if args.screenshot:
        out = screenshot(jobs, Path(args.screenshot), args.price_per_gpu_hour, args.width)
        print(f"wrote {out}")
        return 0
    return serve(jobs, args.price_per_gpu_hour, args.host, args.port, args.open)


def cmd_results(args: argparse.Namespace) -> int:
    job = JobDir(Path(args.job))
    job.read_meta()
    out = Path(args.out) if args.out else job.results_file
    with Store(job.state_file) as store:
        counts = store.counts()
        if not counts.finished and not args.partial:
            raise JobError(
                f"job has {counts.done} of {counts.total} results; pass --partial to export anyway"
            )
        n = write_jsonl(out, (r.to_line() for r in store.results()))
    print(f"wrote {n} results to {out}")
    return 0


def cmd_worker(args: argparse.Namespace) -> int:
    from .worker import Worker

    worker = Worker(
        Path(args.job),
        backend_from_args(args),
        batch_size=args.batch_size,
        lease_s=args.lease_s,
        worker_id=args.worker_id,
        quiet=args.quiet,
        pool=args.pool,
        price=args.price_per_gpu_hour,
        max_batch_s=args.max_batch_s,
    )
    worker.install_signal_handlers()
    reason = worker.run()
    return 0 if reason in ("finished", "stopped") else 1


TOPICS = (
    "the history of the bicycle",
    "why bread rises",
    "how a transistor switches",
    "what a tide is",
    "how to brew tea",
    "where rivers get their water",
    "the rules of chess",
    "how glass is made",
    "the life of a honeybee",
    "why the sky is blue",
)


def cmd_gen(args: argparse.Namespace) -> int:
    rng = random.Random(args.seed)
    lo, hi = args.min_tokens, args.max_tokens
    prefixes = []
    for g in range(args.prefix_groups):
        head = f"You are assistant {g}. Answer briefly and only about {TOPICS[g % len(TOPICS)]}. "
        prefixes.append((head * (args.prefix_chars // len(head) + 1))[: args.prefix_chars])
    lines = []
    for i in range(args.count):
        topic = rng.choice(TOPICS)
        prompt = f"Explain {topic} in {rng.randint(1, 4)} sentences."
        if prefixes:
            prompt = prefixes[rng.randrange(len(prefixes))] + "\n" + prompt
        req = Request(
            id=f"req-{i:06d}",
            prompt=prompt,
            max_tokens=rng.randint(lo, hi),
            params={"temperature": 0.0},
        )
        lines.append(req.to_line())
    n = write_jsonl(Path(args.out), lines)
    print(f"wrote {n} requests to {args.out}")
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    """Offline planning from pool priors, or from a job's measured pool statistics."""
    backend = backend_from_args(args)
    pools = pools_from_args(args, backend)
    if not pools:
        raise JobError("plan needs at least one --pool with rate=... (and optionally waste=...)")
    remaining = args.remaining
    measured: dict = {}
    if args.job:
        job = JobDir(Path(args.job))
        job.read_meta()
        with Store(job.state_file) as store:
            c = store.counts()
            remaining = c.total - c.done if remaining is None else remaining
            measured = store.pool_stats()
    if remaining is None:
        raise JobError("plan needs --remaining N or --job DIR")
    ests = []
    for p in pools:
        st = measured.get(p.name)
        running = (st["billed_s"] - st["startup_s"] * st["workers"]) if st else 0.0
        if st and st["done"] >= 8 and running > 0:
            rate, waste = st["done"] / running, 0.0
        elif p.rate_prior is not None:
            rate, waste = p.rate_prior, p.waste_prior
        else:
            raise JobError(f"pool {p.name}: no measurements and no rate= prior")
        startup = p.startup_prior_s
        if st and st.get("startup_ready_s") is not None:
            startup = st["startup_ready_s"]
        ests.append(
            PoolEstimate(
                p.name,
                p.price_per_gpu_hour,
                p.max_workers or 0,
                rate,
                waste,
                0,
                startup,
                current=st["alive"] if st else 0,
            )
        )
    result = plan(remaining, args.deadline_s, ests)
    if args.json:
        print(json.dumps(result.to_dict(), indent=1))
    else:
        print(format_plan(result, ests))
    return 0 if result.deadline_met else 3


def cmd_fleet(args: argparse.Namespace) -> int:
    from .fleet import Fleet, FleetConfig, dump, format_fleet

    chaos = None
    if args.chaos_mean_s is not None:
        chaos = ChaosConfig(
            mean_interval_s=args.chaos_mean_s,
            hard_fraction=args.chaos_hard_fraction,
            seed=args.chaos_seed,
            max_kills=args.chaos_max_kills,
        )
    cfg = FleetConfig(
        workers=args.workers,
        backend=backend_from_args(args),
        batch_size=args.batch_size,
        lease_s=args.lease_s,
        price_per_gpu_hour=args.price_per_gpu_hour,
        chaos=chaos,
        restart_delay_s=args.restart_delay_s,
        grace_s=args.grace_s,
        tick_s=args.tick_s,
        timeout_s=args.timeout_s,
        verbose=args.verbose,
        deadline_s=args.deadline_s,
        hold_s=args.hold_s,
    )
    for j in args.job:
        if not JobDir(Path(j)).exists():
            raise JobError(f"{j} is not a job directory; submit it first")
    result = Fleet([Path(j) for j in args.job], cfg).run()
    print(dump(result) if args.json else format_fleet(result))
    if result["finished"]:
        return 0
    return 130 if result["interrupted"] else 3


def cmd_trace(args: argparse.Namespace) -> int:
    """Write the kills of a job's runs as a trace, seconds from the start of each run."""
    job = JobDir(Path(args.job))
    job.read_meta()
    kills: list[TraceKill] = []
    with Store(job.state_file) as store:
        runs = store.runs()
        if not runs:
            raise JobError("the job has no runs yet")
        starts = sorted(r["started_at"] for r in runs)
        for kind in ("kill_soft", "kill_hard"):
            for ev in store.events(kind):
                run_start = max((s for s in starts if s <= ev["ts"]), default=starts[0])
                detail = json.loads(ev["detail"]) if ev.get("detail") else {}
                pool = detail.get("pool") if isinstance(detail, dict) else None
                kills.append(TraceKill(ev["ts"] - run_start, kind == "kill_hard", pool))
    kills.sort(key=lambda k: k.t_s)
    write_trace(args.out, kills)
    print(f"wrote {len(kills)} kills to {args.out}")
    return 0


def cmd_simulate(args: argparse.Namespace) -> int:
    from .simulate import (
        SimConfig,
        format_sim,
        lengths_from_requests,
        mean_lengths,
        simulate,
        simulate_baseline,
        sweep_mean_interval,
    )

    if args.requests:
        lengths = lengths_from_requests(read_requests(Path(args.requests)))
    elif args.count:
        lengths = mean_lengths(args.count, args.mean_tokens)
    else:
        raise JobError("simulate needs --requests FILE or --count N")
    chaos = None
    if args.chaos_mean_s is not None:
        chaos = ChaosConfig(
            mean_interval_s=args.chaos_mean_s,
            hard_fraction=args.chaos_hard_fraction,
            seed=args.chaos_seed,
            max_kills=args.chaos_max_kills,
        )
    cfg = SimConfig(
        lengths=lengths,
        workers=args.workers,
        batch_size=args.batch_size,
        lease_s=args.lease_s,
        per_token_s=args.per_token_s,
        prefill_s=args.prefill_s,
        startup_s=args.startup_s,
        chaos=chaos,
        trace=trace_from_args(args),
        chaos_seed=args.chaos_seed,
        restart_delay_s=args.restart_delay_s,
        grace_s=args.grace_s,
        poll_s=0.2,
        price_per_gpu_hour=args.price_per_gpu_hour,
        commit_s=args.commit_s,
        timeout_s=args.timeout_s,
    )
    if args.sweep:
        intervals = [None if p in ("none", "0") else float(p) for p in args.sweep.split(",")]
        rows = sweep_mean_interval(cfg, intervals, seeds=args.seeds)
        if args.json:
            print(json.dumps({"params": cfg.params(), "rows": rows}, indent=1))
        else:
            print(
                "| mean s between kills | platform time s | baseline time s | platform wasted %"
                " | baseline wasted % | platform cost $ | baseline cost $ |"
            )
            print("|---|---|---|---|---|---|---|")
            for r in rows:
                m = "none" if r["mean_interval_s"] is None else f"{r['mean_interval_s']:g}"
                bw = (
                    f"{r['baseline_wall_s']:.0f}"
                    if r["baseline_finished"] == r["runs"]
                    else f"unfinished in {r['runs'] - r['baseline_finished']}/{r['runs']} runs"
                )
                print(
                    f"| {m} | {r['wall_s']:.0f} | {bw} | {r['wasted_fraction'] * 100:.1f}"
                    f" | {r['baseline_wasted_fraction'] * 100:.1f} | {r['cost']:.2f}"
                    f" | {r['baseline_cost']:.2f} |"
                )
        return 0
    result = simulate(cfg)
    base = simulate_baseline(cfg)
    if args.json:
        print(
            json.dumps(
                {"params": cfg.params(), "platform": result.to_dict(), "baseline": base.to_dict()},
                indent=1,
            )
        )
    else:
        print("platform")
        print(format_sim(result))
        print("baseline (one process, restart from scratch)")
        print(format_sim(base))
    return 0 if result.finished else 3


def cmd_snapshot(args: argparse.Namespace) -> int:
    from .backends.vllm_backend import make_snapshot

    engine: dict = {}
    if args.tensor_parallel_size != 1:
        engine["tensor_parallel_size"] = args.tensor_parallel_size
    if args.max_model_len:
        engine["max_model_len"] = args.max_model_len
    meta = make_snapshot(args.model, Path(args.out), args.dtype, **engine)
    print(f"snapshot of {meta['model']} written to {args.out} in {meta['serialize_s']:.0f}s")
    print(f"load it with: --backend-opt snapshot={args.out}")
    return 0


def cmd_baseline(args: argparse.Namespace) -> int:
    from .baseline import BaselineConfig, dump, format_baseline, run_baseline

    chaos = None
    if args.chaos_mean_s is not None:
        chaos = ChaosConfig(
            mean_interval_s=args.chaos_mean_s,
            hard_fraction=args.chaos_hard_fraction,
            seed=args.chaos_seed,
            max_kills=args.chaos_max_kills,
        )
    cfg = BaselineConfig(
        backend=backend_from_args(args),
        batch_size=args.batch_size,
        chaos=chaos,
        restart_delay_s=args.restart_delay_s,
        timeout_s=args.timeout_s,
        price_per_gpu_hour=args.price_per_gpu_hour,
        verbose=args.verbose,
    )
    result = run_baseline(Path(args.requests), Path(args.out), cfg)
    print(dump(result) if args.json else format_baseline(result))
    return 0 if result.finished else 3


def cmd_baseline_attempt(args: argparse.Namespace) -> int:
    from .baseline import run_attempt

    n = run_attempt(Path(args.requests), Path(args.out), backend_from_args(args), args.batch_size)
    print(f"wrote {n} results to {args.out}", file=sys.stderr)
    return 0


# ---- parser -----------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="presafe",
        description="Batch LLM inference that survives workers being killed at any time.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="command")

    p = sub.add_parser("submit", help="create a job directory from a JSONL request file")
    p.add_argument("requests", help="JSONL file: {id, prompt, max_tokens, ...} per line")
    p.add_argument("--job", required=True, help="job directory to create")
    p.add_argument("--name")
    add_group_arg(p)
    add_owner_args(p)
    p.set_defaults(func=cmd_submit)

    p = sub.add_parser("run", help="run a job with N workers until every request is done")
    p.add_argument("--job", required=True)
    p.add_argument("--requests", help="submit this file first if the job does not exist yet")
    add_group_arg(p)
    add_owner_args(p)
    add_run_args(p)
    add_worker_args(p)
    add_backend_args(p)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("resume", help="continue an interrupted job; same options as run")
    p.add_argument("--job", required=True)
    add_run_args(p)
    add_worker_args(p)
    add_backend_args(p)
    p.set_defaults(func=lambda a: cmd_run(a, resume=True))

    p = sub.add_parser("status", help="progress, wasted work and cost")
    p.add_argument("--job", required=True)
    p.add_argument("--price-per-gpu-hour", type=float, default=2.0)
    p.add_argument("--html", help="also write an HTML dashboard to this file")
    p.add_argument("--json", action="store_true")
    p.add_argument(
        "--watch", type=float, metavar="SECONDS", help="redraw every N seconds until finished"
    )
    p.set_defaults(func=cmd_status)

    p = sub.add_parser(
        "ui", help="serve the dashboard for one or more jobs on 127.0.0.1 (live, or finished)"
    )
    p.add_argument("--job", action="append", required=True, help="job directory, repeatable")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--price-per-gpu-hour", type=float, default=2.0)
    p.add_argument("--open", action="store_true", help="open the page in the default browser")
    p.add_argument(
        "--screenshot", metavar="PNG", help="instead of serving: render the page to a PNG"
    )
    p.add_argument("--width", type=int, default=1280, help="viewport width for --screenshot")
    p.set_defaults(func=cmd_ui)

    p = sub.add_parser("results", help="export results as JSONL in request order")
    p.add_argument("--job", required=True)
    p.add_argument("--out", help="default <job>/results.jsonl")
    p.add_argument("--partial", action="store_true", help="export even if the job is unfinished")
    p.set_defaults(func=cmd_results)

    p = sub.add_parser("worker", help="run one worker process (the coordinator starts these)")
    p.add_argument("--job", required=True)
    p.add_argument("--worker-id")
    p.add_argument("--pool", default="default")
    p.add_argument("--price-per-gpu-hour", type=float)
    p.add_argument("--quiet", action="store_true")
    add_worker_args(p)
    add_backend_args(p)
    p.set_defaults(func=cmd_worker)

    p = sub.add_parser(
        "fleet", help="run several jobs on one set of workers with fair shares and budgets"
    )
    p.add_argument("--job", action="append", required=True, help="job directory, repeatable")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--chaos-mean-s", type=float)
    p.add_argument("--chaos-hard-fraction", type=float, default=0.5)
    p.add_argument("--chaos-seed", type=int, default=0)
    p.add_argument("--chaos-max-kills", type=int)
    p.add_argument("--restart-delay-s", type=float, default=0.0)
    p.add_argument("--grace-s", type=float, default=5.0)
    p.add_argument("--tick-s", type=float, default=0.5, help="how often shares are recomputed")
    p.add_argument(
        "--deadline-s", type=float, help="seconds the jobs should finish in; shown by status and ui"
    )
    p.add_argument(
        "--hold-s",
        type=float,
        default=30.0,
        help="a worker handed to a job stays with it at least this long (default 30)",
    )
    p.add_argument("--price-per-gpu-hour", type=float, default=2.0)
    p.add_argument("--timeout-s", type=float)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--json", action="store_true")
    add_backend_args(p)
    add_worker_args(p)
    p.set_defaults(func=cmd_fleet)

    p = sub.add_parser("trace", help="write the kills of a job as a replayable trace")
    p.add_argument("--job", required=True)
    p.add_argument("--out", required=True, help="CSV with t_s,kind,pool")
    p.set_defaults(func=cmd_trace)

    p = sub.add_parser(
        "simulate",
        help="predict time, waste and cost of a job under a kill schedule or trace",
    )
    p.add_argument("--requests", help="request file; each request runs to its max_tokens")
    p.add_argument("--count", type=int, help="instead of --requests: this many requests")
    p.add_argument("--mean-tokens", type=int, default=128, help="tokens per request with --count")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lease-s", type=float, default=30.0)
    p.add_argument("--per-token-s", type=float, required=True, help="one decode step, whole batch")
    p.add_argument("--prefill-s", type=float, default=0.0, help="per request")
    p.add_argument("--startup-s", type=float, default=0.0, help="process start to model loaded")
    p.add_argument("--commit-s", type=float, default=0.0, help="store overhead per result")
    p.add_argument("--chaos-mean-s", type=float)
    p.add_argument("--chaos-hard-fraction", type=float, default=0.5)
    p.add_argument("--chaos-seed", type=int, default=0)
    p.add_argument("--chaos-max-kills", type=int)
    p.add_argument("--chaos-trace", metavar="CSV")
    p.add_argument("--restart-delay-s", type=float, default=0.0)
    p.add_argument("--grace-s", type=float, default=5.0)
    p.add_argument("--price-per-gpu-hour", type=float, default=2.0)
    p.add_argument("--timeout-s", type=float)
    p.add_argument(
        "--sweep",
        metavar="LIST",
        help="mean seconds between kills to compare, e.g. none,600,180,60; prints a table",
    )
    p.add_argument("--seeds", type=int, default=5, help="runs per sweep point")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_simulate)

    p = sub.add_parser(
        "snapshot", help="serialize a model with tensorizer for fast worker cold starts"
    )
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True, help="directory for model.tensors and snapshot.json")
    p.add_argument("--dtype", default="auto")
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--max-model-len", type=int)
    p.set_defaults(func=cmd_snapshot)

    p = sub.add_parser(
        "plan", help="how many workers of each pool finish by a deadline at the lowest cost"
    )
    p.add_argument("--job", help="read remaining requests and measured pool rates from a job")
    p.add_argument("--remaining", type=int, help="requests left (instead of --job)")
    p.add_argument("--deadline-s", type=float, help="seconds from now; none means cheapest")
    p.add_argument("--pool", action="append", default=[], metavar="SPEC", required=True)
    p.add_argument("--price-per-gpu-hour", type=float, default=2.0)
    p.add_argument("--chaos-seed", type=int, default=0)
    p.add_argument("--json", action="store_true")
    add_backend_args(p)
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser(
        "baseline",
        help="the naive approach for comparison: one process, restart from scratch after a kill",
    )
    p.add_argument("requests")
    p.add_argument("--out", required=True, help="results file to write when an attempt finishes")
    p.add_argument("--chaos-mean-s", type=float)
    p.add_argument("--chaos-hard-fraction", type=float, default=0.5)
    p.add_argument("--chaos-seed", type=int, default=0)
    p.add_argument("--chaos-max-kills", type=int)
    p.add_argument("--restart-delay-s", type=float, default=0.0)
    p.add_argument("--price-per-gpu-hour", type=float, default=2.0)
    p.add_argument("--timeout-s", type=float)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--json", action="store_true")
    p.add_argument("--batch-size", type=int, default=16)
    add_backend_args(p)
    p.set_defaults(func=cmd_baseline)

    p = sub.add_parser("baseline-attempt", help="one baseline attempt (started by baseline)")
    p.add_argument("requests")
    p.add_argument("--out", required=True)
    p.add_argument("--batch-size", type=int, default=16)
    add_backend_args(p)
    p.set_defaults(func=cmd_baseline_attempt)

    p = sub.add_parser("gen", help="write a synthetic request file")
    p.add_argument("--count", type=int, default=1000)
    p.add_argument("--out", required=True)
    p.add_argument("--min-tokens", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--prefix-groups",
        type=int,
        default=0,
        help="give each request one of N shared prompt prefixes (system prompts)",
    )
    p.add_argument("--prefix-chars", type=int, default=512, help="length of each shared prefix")
    p.set_defaults(func=cmd_gen)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 2
    try:
        return int(args.func(args))
    except JobError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
