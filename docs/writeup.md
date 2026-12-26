# Write-up: finishing batch LLM inference on GPUs that disappear

## The question

How cheaply can a million requests finish when the GPUs running them keep being taken away? Spot and preemptible GPUs cost a third or less of on-demand ones, but a plain batch run that restarts from scratch after each preemption can end up slower and more expensive than running on-demand from the start. The project measures what checkpointing must save, and how often, so that the recovery costs less than the work it protects, and whether the cheaper GPUs then win.

## The design

- **One SQLite file per job is the queue and the checkpoint store.** Requests are `pending`, `leased` or `done`; a worker commits each result together with its state change in one transaction, so a process killed at any instruction leaves nothing half-recorded. The coordinator keeps no state and can be killed too.
- **The checkpoint unit is one finished request.** The two knobs are batch size (decode work in flight, lost on a hard kill) and lease length (how long a dead worker's requests stay stuck). `scripts/policy_sweep.py` measures both.
- **First commit wins.** A result from a worker whose lease expired is rejected and counted as wasted GPU time, so a request can never carry two results.
- **A hung engine gives its requests up.** The lease-renewal thread refuses to renew a batch older than `--max-batch-s`, so a worker that is alive but stuck loses its leases like a dead one, and its late results are rejected. Found by the hung-worker test: before the rule, a renewing thread kept a stuck worker's requests forever.
- **Two kinds of kill.** A preemption notice (SIGTERM, CTRL_BREAK on Windows, plus a stop flag in the state file) lets the worker commit finished sequences and release the rest at once. A hard kill leaves leases to expire and be reclaimed. The built-in chaos schedule mixes both.
- **Requests sharing a prompt prefix go to the same worker**, so vLLM's prefix cache serves the shared system prompt instead of every worker prefilling every prefix.
- **Pools and a deadline-aware planner.** Cheap preemptible pools and fast on-demand pools run side by side; with a deadline, the coordinator re-plans pool sizes from measured results per running worker-second, charging the startup of workers it would add and treating running ones as paid for. It picks the cheapest plan that meets the deadline.
- **Snapshots and KV tiers.** `presafe snapshot` serializes a model with vLLM's tensorizer for a single-read cold start. `kv_cache=lmcache` puts evicted KV blocks in CPU memory and on disk through LMCache's vLLM connector, so a replacement worker finds the prefix blocks its predecessor computed.
- **Fair shares and budgets across jobs.** `presafe fleet` splits one set of workers among jobs by weighted water-filling with a least-served-per-weight tie-break, and stops a job's workers with a notice when its spend reaches its budget. Shares move only when a job finishes, runs out of budget or runs low on work, because moving a worker costs a model load.
- **Wasted work is measured**: billed worker seconds minus compute attributed to accepted results, with startup and rejected results broken out.

## What was rejected

- A results file appended by workers next to the queue: a crash between the append and the state change is exactly the double count the project exists to prevent.
- Last-writer-wins on a lease race: an exported result could change under the reader.
- Estimating waste from lease timing: it cannot see work lost inside a hard-killed process.
- Sorting the request file by prefix at submit time: a long run of one group would idle the other workers at the end, and leases interleave anyway. Leasing by group affinity keeps the cache benefit and the file order of the output.
- A closed-form split of workers by price ratio: pool maxima, integer counts and startup make the cheapest plan a corner case the search finds and a formula misses.
- Re-planning on every result: flipping pools pays a model load each time. Sunk startup and a fixed interval keep the plan steady.
- Saving partial decode state per request in the store: KV tensors for one sequence run to hundreds of megabytes, and the engine already owns a cache hierarchy built for this.

## Results so far

Every number below comes from a run of the command named next to it; the raw files are in `results/`. All of them use the deterministic test engine under `tests/`, which reproduces the shape of GPU decoding (a fixed step time for the whole batch) on a CPU; `docs/gpu-runbook.md` lists the commands that take the same measurements with vLLM on a GPU and the file each writes.

**Chaos run (GitHub Actions, ubuntu, 4 CPUs, Python 3.13, `results/long/chaos_10k_actions.json`):** 10,000 requests on 4 workers with a kill every 0.6 s on average, 19 soft and 14 hard, 37 worker processes in all: 10,000 results, 0 duplicates, 0 gaps, 108 leases reclaimed after expiry, 108 released on notice, 200 results retried, 0 late results, output identical to the run without kills. Wall time 18.0 s against 3.9 s without kills; 37.6 % of billed worker time wasted, 10.0 s of it startup. In the fleet tests, two jobs at weights 3 and 1 on 4 workers hold 3 and 1 workers while both have work and the spend ratio between them stays within 2.2 to 3.8 (3.0 observed), after which the remaining job takes all 4; a job with a $1.50 budget at $1 per worker second is stopped at $1.50 plus at most one tick and one grace period, and resumes once the budget is raised. Prefix grouping with the test engine cut prefill compute by more than three times against file order and the number of group switches from 167 to 15 (`tests/test_grouping.py`). The two-pool planner test puts the whole job on the cheap pool under a loose deadline and adds the fast pool under a tight one (`tests/test_pools.py`).

**Interruption simulator (this laptop, CPU only; `scripts/simulate_sweep.py`, `results/simulator_sweep.json`):** for 10,000 requests of 128 tokens on 2 workers with a 30 ms decode step, 50 ms prefill, 90 s model load, 60 s leases and half the kills hard, the platform finishes in 1,542 s without kills and in 1,654 / 2,046 / 3,317 s at a mean of 600 / 180 / 60 s between kills, wasting 6 / 12 / 29 / 56 % of billed GPU time. The plain batch run that restarts from scratch finishes 9 of 10 runs at 600 s between kills, 1 of 10 at 180 s and none at 60 s within a 4 hour timeout, so its cost there is the timeout. The simulator agrees with runs of the real worker processes on kill counts, worker counts and lease bookkeeping, and predicts wall time within the tolerance `tests/test_simulate.py` states; `--commit-s` and `--startup-s` take the store's commit cost and the process startup from a measured run.

**Load and failure tests (CI, every push):** eight threads on one state file commit 2,000 results with no duplicate and no gap; eight worker processes under a kill a second finish 800 requests; workers that crash at their third batch are replaced until 240 requests are done; a worker that hangs for 4 s with 1 s leases and a 2 s batch limit loses its 16 leases to the other worker and has every late result rejected; a coordinator killed after 40 results leaves a job that `resume` finishes with exactly 1,500 results. The big versions (20,000 commits with 1 to 64 writers, 32 workers, the 10,000-request chaos run) run weekly on GitHub Actions (`.github/workflows/long.yml`) and upload their reports; `results/long/` holds the ones recorded so far.
