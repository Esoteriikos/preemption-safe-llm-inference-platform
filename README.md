# preemption-safe-llm-inference-platform

A batch LLM inference platform that finishes large request files on GPUs that can be taken away at any time. The question it answers: how cheaply can a million requests finish when GPUs keep disappearing?

A job is a JSONL file of requests. Workers lease requests from a SQLite queue, run them through vLLM, and commit each result together with its state change in one transaction. Every result a worker committed stays committed, a kill at any instant costs at most the batch being decoded, every request ends with exactly one result, and the coordinator can die too: `resume` continues from the last commit. A built-in chaos mode kills workers on a schedule so recovery is exercised on every run, and the status view reports billed, useful and wasted GPU time and the cost.

## Dashboard

![One screen for the job ann in a fleet of four workers shared by three owners: 1,800 of 1,800 done, the 5 min deadline met with 3.6 min to spare, 16.8% of the budget spent; a timeline of its five worker processes, one marked S for a soft kill and one H for a hard kill; results per second with workers alive under it; 80.9% of billed GPU time useful; the table of the three jobs with owner, weight, share of worker time while all three ran and over the whole run, spend, dollars per 1,000 requests and budget; a searchable table of every request with its attempts and the worker that finished it.](docs/ui-fleet.png)

```
uv run presafe ui --job jobs/ann --job jobs/bob --job jobs/cara --open
```

Look at the top row and the fleet table: how far the job is, how much of the deadline and the budget it has used, and that each owner's share of worker time while all three jobs ran matches their weight. The picture is a recorded 3,600-request run of three jobs (weights 3, 1 and 2, each with a budget, a 5 min deadline) on four workers, with a kill every 45 s on average, half of them with notice, on the deterministic test engine under `tests/` rather than on a GPU; the page says so in its header. The page updates every 2 s while a job runs, opens a finished job, and `presafe status --html FILE` writes the same page with the data inside it. Plain HTML, CSS and JavaScript from this package, served on 127.0.0.1, no outside requests.

## Quickstart

Python 3.12+, a CUDA machine with vLLM.

```
git clone https://github.com/Esoteriikos/preemption-safe-llm-inference-platform
cd preemption-safe-llm-inference-platform
uv sync --group dev --extra vllm        # or: pip install -e ".[vllm]"
```

Write 2,000 requests and run them on two workers, killing a random worker every 120 s on average (half of the kills arrive with a 30 s notice, half with none):

```
uv run presafe gen --count 2000 --out requests.jsonl
uv run presafe run --job jobs/demo --requests requests.jsonl --workers 2 \
    --model Qwen/Qwen2.5-7B-Instruct --batch-size 16 --lease-s 60 \
    --chaos-mean-s 120 --chaos-hard-fraction 0.5 --grace-s 30
```

What happens: the job directory is created with a copy of the requests and a `state.sqlite` queue. Each worker loads the model with `vllm.LLM`, leases 16 requests, decodes them, and commits each result as it comes back. A killed worker's unfinished leases either go back to the queue at once (notice received) or expire after 60 s and are reclaimed by another worker (no notice). The coordinator starts a replacement worker after every exit. When every request is done the workers exit on their own and a summary prints:

```
job demo [##############################] 100.0%  finished
  requests   done / pending / leased / expired leases / total
  time       elapsed, eta, requests per second, tokens per second
  workers    alive, total started, soft and hard kills, restarts
  gpu time   billed (sum of worker lifetimes), useful (decode time behind accepted results),
             wasted (the difference), of which startup and rejected late results
  recovery   leases reclaimed, leases released, results rejected, results retried
  cost       billed GPU time at --price-per-gpu-hour, and the estimate for the whole job
```

Then:

```
uv run presafe results --job jobs/demo                     # jobs/demo/results.jsonl, input order
uv run presafe status --job jobs/demo --watch 2 --html dash.html   # live view while a job runs
uv run presafe resume --job jobs/demo --workers 2 --model Qwen/Qwen2.5-7B-Instruct
```

`resume` takes the same options as `run` and works after any kind of stop: a timeout, Ctrl-C, or the coordinator and all workers being killed.

With a vLLM server already running (`vllm serve Qwen/Qwen2.5-7B-Instruct`), workers can call it instead of loading the model themselves:

```
uv run presafe run --job jobs/demo --requests requests.jsonl --workers 4 \
    --backend vllm-server --backend-opt url=http://127.0.0.1:8000/v1
```

Workers on several machines can share one job: put the job directory on storage they all see and start `presafe worker --job <dir> --model ...` on each; the coordinator is only needed for restarts and chaos.

Several jobs from several people can share one set of GPUs. Each job carries an owner, a fair-share weight and an optional budget, and `fleet` keeps the workers split by weight and stops a job's workers when its spend reaches its budget. Whole workers rarely split exactly by weight, so the odd worker takes turns between the jobs that are owed a fraction; a job keeps a worker it was handed for at least `--hold-s` (30 s by default), so a turn always outlasts the model load it starts with:

```
uv run presafe submit ann.jsonl --job jobs/ann --owner ann --weight 3 --budget-usd 40
uv run presafe submit bob.jsonl --job jobs/bob --owner bob --weight 1
uv run presafe fleet --job jobs/ann --job jobs/bob --workers 4 --model Qwen/Qwen2.5-7B-Instruct
```

Commands: `submit` (create a job without running it), `run`, `resume`, `status`, `ui` (the dashboard), `results`, `worker`, `fleet` (several jobs on one set of workers), `plan` (pool sizes for a deadline), `simulate` (time and cost under a kill schedule), `trace` (record a run's kills), `snapshot` (serialize a model for fast cold starts), `gen` (write a request file), `baseline` (the plain batch run used for comparison). `presafe <command> --help` lists the options.

**File formats.** A request line is `{"id": "r1", "prompt": "...", "max_tokens": 128}` plus any of `temperature`, `top_p`, `seed`, `stop`, which go to the sampler unchanged. A result line is `{"id", "text", "tokens", "finish_reason", "worker_id", "attempt", "compute_s"}`. Ids must be unique; results come out in request order.

## Results

Every number below was measured by the command shown, on the machine and workload stated, and its raw file is in [`results/`](results/). Design trade-offs are discussed in [`docs/writeup.md`](docs/writeup.md).

### Exactly one result per request under random kills

Measured on GitHub Actions (ubuntu, 4 CPUs, Python 3.13.18, commit `79e2cfc`) with the deterministic test engine under `tests/`, which reproduces the shape of GPU decoding (a fixed step time for the whole batch) without a GPU. Workload: 10,000 requests, 4 workers replaced after every exit, batch 16, 1 s leases, a kill every 0.6 s on average, half of them hard. Raw report: [`results/long/chaos_10k_actions.json`](results/long/chaos_10k_actions.json).

| requests | results | duplicates | gaps | kills soft / hard | worker processes | leases reclaimed / released | results retried | late results rejected | output equal to the run without kills |
|---|---|---|---|---|---|---|---|---|---|
| 10,000 | 10,000 | 0 | 0 | 19 / 14 | 37 | 108 / 108 | 200 | 0 | yes |

```
uv run pytest -q --runslow tests/test_chaos.py::test_chaos_10k      # PRESAFE_CHAOS_REPORT=path writes the JSON
```

The same check runs against vLLM on a CUDA machine with `uv run pytest -m gpu`, and `docs/gpu-runbook.md` lists the GPU measurements with the file each one writes.

### One state file under many writers

Measured on GitHub Actions (ubuntu, 4 CPUs, commit `f757c13`): threads in one process, each with its own connection to one SQLite state file, leasing batches of 16 and committing results as fast as the store allows. Every run ends with one result per request, no duplicate and no gap. Raw report: [`results/long/load_actions.json`](results/long/load_actions.json).

| writers | commits | commits per second | seconds |
|---|---|---|---|
| 1 | 20,000 | 4,811 | 4.2 |
| 4 | 20,000 | 4,503 | 4.4 |
| 16 | 20,000 | 4,395 | 4.6 |
| 64 | 20,000 | 3,355 | 6.0 |

In the same workflow, 32 worker processes on a 40,000 request job under a kill a second (41 soft, 38 hard, 111 processes in all, 309 leases reclaimed) finished in 100 s with one result per request.

```
gh workflow run "long runs"                                   # or: uv run pytest -q --runslow -m slow
gh run download --name long-run-reports --dir results/long    # PRESAFE_LOAD_REPORT holds the JSON
```

### Predicted cost against the interruption rate

From the interruption simulator, `presafe simulate`, which models the platform as the worker and coordinator implement it and the plain batch run that restarts from scratch, under the same kill schedule. Workload: 10,000 requests of 128 tokens, 2 workers, batch 16, a 30 ms decode step, 50 ms prefill per request, 90 s model load, 60 s leases, half the kills hard, 10 seeds per row, $2 per GPU hour, 4 hour timeout. Raw numbers: [`results/simulator_sweep.json`](results/simulator_sweep.json).

| mean s between kills | platform time s | baseline time s | platform wasted % | baseline wasted % | platform cost $ | baseline cost $ | kills |
|---|---|---|---|---|---|---|---|
| none | 1542 | 1542 | 6.0 | 5.8 | 1.71 | 1.71 | 0.0 |
| 600 | 1654 | finished in 9 of 10 runs | 12.1 | 54.0 | 1.84 | 4.79 | 2.6 |
| 180 | 2046 | finished in 1 of 10 runs | 28.7 | 92.9 | 2.27 | 12.21 | 12.8 |
| 60 | 3317 | finished in 0 of 10 runs | 55.7 | 100.0 | 3.68 | 16.00 | 56.8 |

```
uv run python scripts/simulate_sweep.py --out results/simulator_sweep.json
```

The simulator is checked against runs of the real worker processes in `tests/test_simulate.py`. `presafe trace --job DIR --out kills.csv` writes the kills a real run saw, and `--chaos-trace kills.csv` replays them in a run or a prediction, so a job can be rehearsed on the exact preemptions a provider delivered.

## Design

**The hard problem** is what to save, and how often, so that checkpointing costs less than the work it protects. The checkpoint unit here is one finished request, and the two knobs are batch size (how much decode work is in flight and lost on a hard kill) and lease length (how long a dead worker's requests stay stuck before another worker may take them). `scripts/policy_sweep.py` measures both, and the KV cache tiers carry the prefill work of a killed worker over to its replacement.

**State lives in one SQLite file per job** (`state.sqlite`, WAL mode). Every request is `pending`, `leased` or `done`. A worker leases a batch with one `UPDATE`, renews its leases from a background thread, and commits each result with the change to `done` in the same transaction. A process killed at any instruction leaves a request either done or still leased; nothing is half-recorded. The coordinator holds no state, so it can die as well. Rejected: a separate results file appended by workers, because a crash between the append and the state change is exactly the double-count this project exists to prevent.

**Exactly one result per request.** The first commit wins. `complete()` only succeeds if the caller still holds the current lease (same owner, same lease generation). When a lease expires and another worker takes the request, the late result from the first worker is rejected and its compute is counted as wasted. Rejected: last-writer-wins, because the first result may already have been exported and would silently change. Rejected: deduplicating at export time, because that leaves the store itself inconsistent.

**Preemption notice vs. hard kill.** A soft kill sends SIGTERM (CTRL_BREAK on Windows) and sets a stop flag in the state file; the worker stops at the next decode boundary, commits finished sequences, releases unfinished leases at once, and exits. A hard kill is `SIGKILL`/`TerminateProcess`; the leases expire and get reclaimed. Both paths run in CI on Linux and Windows. A worker whose engine stops making progress is handled too: its renewal thread stops renewing the leases of a batch that has run longer than `--max-batch-s` (default twenty leases), so the requests expire and another worker takes them, and the late results are rejected when the hung worker wakes up.

**Requests that share a prompt prefix go to the same worker.** At submit time every request gets a group key (`--group-by prefix:N`, the first N prompt characters; `field:NAME`; or `none`). A worker's lease asks first for the group it just worked on, then for the group with the most work left, then for anything in file order. So a shared system prompt stays on one worker in runs of batches and vLLM's prefix cache (on by default) serves it, instead of every worker paying the prefill for every prefix and evicting each other's blocks. Results are still exported in file order. Rejected: sorting the whole file by prefix at submit time, because a long run of one group would leave other workers idle at the end and would break the one-group-per-worker affinity anyway once leases interleave.

**Cheap or fast GPUs, chosen against a deadline.** A run can have several worker pools (`--pool NAME:workers=N,price=P,max_workers=M,chaos_mean_s=S,opt.url=...`), for example spot GPUs that are cheap and taken away often, and on-demand GPUs that are not. With `--deadline-s`, the coordinator re-plans the pool sizes every `--replan-s` seconds: for every combination of counts within each pool's maximum it computes the expected finish time from the measured results per running worker-second of that pool, and the cost as price times running time plus the startup of every worker it would have to add (running workers have paid theirs). It picks the cheapest plan that meets the deadline, or the fastest if none does, and spawns or stops workers to match. Until a pool has produced enough results its `rate=` prior is used; a pool with neither is left at its configured size. Rejected: a closed-form split by price ratio, because pool maxima, integer counts and startup make the cheapest plan a corner that the search finds directly and a formula misses. Rejected: re-planning on every result, because a plan that flips pools pays a model load each time; the sunk-startup rule and a fixed interval keep it steady.

**Model snapshots for faster cold starts.** Every preemption costs one model load before the replacement worker produces anything, and the coordinator bills that time. `presafe snapshot` serializes a model once with vLLM's tensorizer; workers started with `--backend-opt snapshot=DIR` load the weights from local disk in one streaming read (`load_format=tensorizer`), instead of reading sharded safetensors files through the Hugging Face cache. `download_dir=DIR` keeps the ordinary cache on a disk that survives the worker for fleets without snapshots.

**KV cache across GPU, CPU memory and disk.** With `--backend-opt kv_cache=lmcache`, workers start vLLM with the LMCache connector (`KVTransferConfig(kv_connector="LMCacheConnectorV1", kv_role="kv_both")`): KV blocks evicted from GPU memory go to a CPU tier (`kv_cpu_gb`) and, with `kv_disk=DIR`, to a disk tier that outlives the worker process. Together with prefix grouping this means the shared prefix of a group is prefilled once per machine, not once per worker lifetime: a replacement worker after a kill finds the prefix blocks on disk. Rejected: saving partial decode state per request in the SQLite store, because the KV tensors of one sequence run to hundreds of megabytes and the engine already owns a cache hierarchy built for exactly this.

**Interruptions are replayable and predictable.** Kills come from a seeded Poisson schedule, or from a trace (`t_s,kind,pool` CSV) recorded from a real run with `presafe trace` or taken from a provider's preemption log. The same schedule drives `presafe simulate`, a discrete-event model of workers, batches, leases, renewals, kills, expiries and restarts with the real coordinator's kill generator, which predicts finish time, wasted GPU time and cost for the platform and for the restart-from-scratch baseline before a GPU hour is spent. Rejected: a closed-form expected-waste formula, because lease expiry, grace periods and replacement startup interact with where in a batch a kill lands; the event model gets those for free and is checked against real runs.

**Fair shares and budgets.** `presafe fleet` runs several jobs on one set of workers. Every tick it reads each job's progress and spend from its own state file and sets how many workers each job's coordinator should hold: weighted water-filling splits the fleet in proportion to weight among jobs that still have work and budget, a job that needs fewer workers than its share hands the rest on, and rounding to whole workers goes to the job that has had the least worker time per unit of weight so far, so shares even out over a run. A job whose spend reaches its budget gets no new workers and its running ones are stopped with a preemption notice, so every result they committed stays; raising the budget and `resume` continues it. Rejected: a global priority queue of requests across jobs, because a worker's prefix cache and group affinity belong to one job, and because budgets are per job, not per request. Rejected: preempting workers to re-balance on every tick, because a worker switch costs a model load; shares move only when a job finishes, runs out of budget, or runs low on work.

**Backends.** `vllm` runs `vllm.LLM` in the worker process; `vllm-server` sends each request of a batch to an OpenAI-compatible endpoint and lets the server batch. Both implement one small interface (load, generate with a stop check, per-result compute attribution), and a deployment can supply its own engine as `module:Class`. The queue, lease, checkpoint and chaos logic is tested with a deterministic test double under `tests/` that reproduces the shape of GPU decoding: fixed wall time per step for the whole batch.

**Wasted work is measured, not estimated:** billed worker seconds minus the compute attributed to accepted results. Startup (process start to model loaded) and rejected results are broken out. Workers are registered by the coordinator at spawn time, so a worker killed before its model finished loading is still billed.

## Resume names

preemption-safe LLM inference platform; spot-instance batch inference; exactly-once result store for LLM workers; fault-injected inference scheduler; deadline-aware GPU pool planner.

## Licence

MIT, see [`LICENSE`](LICENSE). Models are downloaded from Hugging Face under their own licences; the example request file is synthetic.
