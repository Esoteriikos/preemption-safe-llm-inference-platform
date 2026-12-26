# preemption-safe-llm-inference-platform

A batch LLM inference platform that finishes large request files on GPUs that can be taken away at any time. The question: how cheaply can a million requests finish when GPUs keep disappearing?

**Status:** Level 1 of 4 (works), 2026-12-25. One command runs a job end to end with random worker kills and loses nothing. No GPU was available while building this: everything runs and is tested with a fake backend that imitates GPU decode timing, and a CPU `transformers` backend proves the real path. See `PLAN.md` for the levels and `results/` for numbers.

## Quickstart

Python 3.12+. No runtime dependencies.

```
git clone https://github.com/Esoteriikos/preemption-safe-llm-inference-platform
cd preemption-safe-llm-inference-platform
uv sync --group dev          # or: pip install -e .
```

Run 200 requests on 4 fake workers, killing a random worker every 2 seconds on average (half of the kills with no warning), each decode step 20 ms, each worker 1 s to "load the model":

```
uv run presafe run --job jobs/demo --requests examples/requests.jsonl --workers 4 \
    --per-token-s 0.02 --startup-s 1 --chaos-mean-s 2 --chaos-seed 1 --grace-s 2 --lease-s 10
```

Output on this machine:

```
submitted 200 requests to jobs/demo
job demo [##############################] 100.0%  finished
  requests   done     200  pending       0  leased     0  (expired 0)  of 200
  time       elapsed    22.1s  eta        -  throughput 9.0 req/s overall, 0.0 req/s recent, 278 tok/s
  workers    alive 0  total 15  kills soft 5 hard 6  restarts 11
  gpu time   billed    75.1s  useful    21.6s  wasted    53.5s (71.2%)  of which startup 44.9s, rejected results 0.0s
  recovery   leases reclaimed 0  released 31  results rejected 0  retried 21
  cost       $0.0417 so far at $2.00/GPU-hour
finished in 22.1s; results: presafe results --job jobs/demo
```

Then `uv run presafe results --job jobs/demo` writes `jobs/demo/results.jsonl`, one line per request in input order. `presafe status --job jobs/demo --watch 1 --html dash.html` shows live progress, wasted work and cost. Kill the coordinator and the workers at any time and `presafe resume --job jobs/demo` continues from the last committed result.

What the numbers mean: 15 worker processes were started to finish a job that 4 could have done, because 11 were killed. Billed GPU time is every worker's lifetime; useful time is the decode time behind results that are in the output; the rest is wasted. Startup dominates here because each kill costs a fresh process plus the simulated 1 s model load (interpreter start on the loaded machine used for this run was about 3 s, which is why startup is 45 s and not 15 s).

Other commands: `submit` (create a job without running it), `gen` (write a synthetic request file), `worker` (what the coordinator spawns; you can also start workers by hand on other machines against the same state file on shared storage).

## Results

All numbers are from the fake backend on a laptop CPU; nothing here has touched a GPU. The baseline comparison (a plain batch run that restarts after each interruption) is level 2 and is not done yet.

| Test | Requests | Results | Duplicates | Gaps | Kills (soft/hard) | Workers started | Wasted GPU time | Results equal chaos-off run |
|---|---|---|---|---|---|---|---|---|
| chaos, 10,000 requests | 10,000 | 10,000 | 0 | 0 | 31 / 31 | 66 (4 at a time) | 101 s of 156 s billed (65%) | yes |

Source: `results/chaos_10k.json`. Configuration: 4 workers, batch 16, lease 1 s, 1 ms per decode step, 0.2 s simulated model load, a kill every 0.6 s on average, half hard. That kill rate is absurd on purpose (a worker lives 2.4 s on average); it exists to shake out races, not to model a cloud. Hardware: Intel Core Ultra 7 155U, 16 GB, Windows 11, Python 3.13.14, commit `7ae035a`. Reproduce:

```
PRESAFE_CHAOS_REPORT=results/chaos_10k.json uv run pytest --runslow tests/test_chaos.py::test_chaos_10k
```

CI runs the same test with 1,500 requests on Linux and Windows, Python 3.12 and 3.13.

## Design

**The hard problem** is what to save, and how often, so that checkpointing costs less than the work it protects. At level 1 the checkpoint unit is one finished request, and the two knobs are batch size (how much decode work is in flight and lost on a hard kill) and lease length (how long a dead worker's requests stay stuck before another worker may take them). Level 2 measures both; level 3 adds partial-sequence checkpoints and KV cache tiers.

**State lives in one SQLite file per job** (`state.sqlite`, WAL mode). Every request is `pending`, `leased` or `done`. A worker leases a batch with one `UPDATE`, renews the leases from a background thread, and commits each result with the state change to `done` in the same transaction. A process killed at any instruction leaves a request either done or still leased; nothing is half-recorded. The coordinator holds no state, so it can die too.

**Exactly one result per request.** The first commit wins. `complete()` only succeeds if the caller still holds the current lease (same owner, same lease generation). When a lease expires and another worker takes the request, the late result from the first worker is rejected and its compute is counted as wasted. Rejected: last-writer-wins, because the first result may already have been exported and would silently change. Rejected: deduplicating at export time, because that leaves the store itself inconsistent.

**Preemption notice vs. hard kill.** A soft kill sends SIGTERM (CTRL_BREAK on Windows) and sets a stop flag in the state file; the backend checks the flag between decode steps, finished sequences are committed, unfinished leases are released at once, and the process exits. A hard kill is `TerminateProcess`/`SIGKILL`; the leases expire and get reclaimed. Both paths are exercised by the chaos test on both platforms in CI.

**Backends are pluggable** behind one interface: `fake` (deterministic tokens, fixed wall time per decode step for the whole batch, which is how a GPU behaves), `transformers` (a real model on CPU, for proving the path), and `vllm` (written to the vLLM API, untested here for lack of a GPU). The fake backend's determinism is what lets the chaos test compare against a chaos-off run byte for byte.

**Wasted work is measured, not estimated:** billed worker seconds minus the compute attributed to accepted results. Startup (process start to model loaded) and rejected results are broken out. Running the 10k chaos test found that a worker killed during interpreter startup was never registered and so never billed; the coordinator now registers workers at spawn time.

## Limits

- No GPU was used. The `vllm` backend has not been run. Throughput and cost numbers come from the fake backend's timing model, and the model's step time is a constant, not a function of batch size or sequence length.
- No baseline comparison yet (level 2). At zero interruptions the platform costs more than a plain batch run: one SQLite transaction per result, lease renewals, and polling. That overhead will be measured and reported.
- The checkpoint unit is a whole request. A hard kill loses the whole in-flight batch, including sequences that were one token from done. Partial-sequence checkpoints and KV cache reuse are level 3.
- A single SQLite file is the one writer. It handled 4 workers committing about 200 results per second on a laptop; it will not handle hundreds of workers. Replacing it with Postgres or a per-shard store is a level 3 or 4 change behind the same `Store` interface.
- Durability is against process death, not power loss (`synchronous=NORMAL`). The state file is meant to live on persistent or network storage, not the preempted VM's local disk.
- Interruptions are simulated by killing processes on one machine. Real spot preemptions, multi-node runs and model snapshot loading need rented GPUs.
- The timing in the quickstart output was taken on a machine that was busy with other work; the interpreter took about 3 s to start, which inflates startup time.

## Resume names

preemption-safe LLM inference platform; spot-instance batch inference; exactly-once result store for LLM workers; fault-injected inference scheduler.
