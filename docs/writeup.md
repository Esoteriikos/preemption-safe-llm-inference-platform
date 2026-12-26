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

Every number below comes from a run of the command named in the README under the same table; the raw JSON is in `results/`. The GPU rows are filled from the runs listed in `docs/gpu-runbook.md`.

**With the deterministic test engine (CI, every push, Linux and Windows, Python 3.12 and 3.13):**

| check | requests | kills soft / hard | workers started | results | duplicates | gaps |
|---|---|---|---|---|---|---|
| chaos (`pytest --runslow tests/test_chaos.py`) | 10,000 | 31 / 31 | 66 | 10,000 | 0 | 0 |

The output of the chaos run is identical to a run without kills. In the fleet tests, two jobs at weights 3 and 1 on 4 workers hold 3 and 1 workers while both have work and the spend ratio between them stays within 2.2 to 3.8 (3.0 observed), after which the remaining job takes all 4; a job with a $1.50 budget at $1 per worker second is stopped at $1.50 plus at most one tick and one grace period, and resumes once the budget is raised. Prefix grouping with the test engine cut prefill compute by more than three times against file order and the number of group switches from 167 to 15 (`tests/test_grouping.py`). The two-pool planner test puts the whole job on the cheap pool under a loose deadline and adds the fast pool under a tight one (`tests/test_pools.py`).

**Interruption simulator (this machine, no GPU involved; `scripts/simulate_sweep.py`, `results/simulator_sweep.json`):** for 10,000 requests of 128 tokens on 2 workers with a 30 ms decode step, 50 ms prefill, 90 s model load, 60 s leases and half the kills hard, the platform finishes in 1,542 s without kills and in 1,654 / 2,046 / 3,317 s at a mean of 600 / 180 / 60 s between kills, wasting 6 / 12 / 29 / 56 % of billed GPU time. The plain batch run that restarts from scratch finishes 9 of 10 runs at 600 s between kills, 1 of 10 at 180 s and none at 60 s within a 4 hour timeout, so its cost there is the timeout. The simulator agrees with runs of the real worker processes on kill counts, worker counts and lease bookkeeping, and predicts wall time within the tolerance `tests/test_simulate.py` states; it does not model the SQLite commit per result or interpreter startup unless `--commit-s` and `--startup-s` are set from a measured run.

**Load and failure tests (CI, every push):** eight threads on one state file commit 2,000 results with no duplicate and no gap; eight worker processes under a kill a second finish 800 requests; workers that crash at their third batch are replaced until 240 requests are done; a worker that hangs for 4 s with 1 s leases and a 2 s batch limit loses its 16 leases to the other worker and has every late result rejected; a coordinator killed after 40 results leaves a job that `resume` finishes with exactly 1,500 results. The big versions (20,000 commits with 1 to 64 writers, 32 workers on 6,000 requests, the 10,000-request chaos run) run weekly on GitHub Actions and their reports fill the README's load table.

**On a GPU:** the rows of the README tables, as they are filled.

## Where it loses

- **No kills.** Against a plain `llm.generate` over the whole file, the platform spends GPU time on one SQLite transaction per result, lease renewals and polling. The `none` row of the baseline comparison is the price of being able to recover.
- **Hard kills lose the whole in-flight batch**, including sequences one token from done. Smaller batches lose less and cost more per result. The checkpoint unit is a finished request, not a token.
- **The in-process vLLM backend honours a preemption notice between batches**, not between decode steps, because `vllm.LLM.generate` is one call. A batch longer than the grace period is lost and reclaimed after the lease expires. The server backend is finer grained because the server batches continuously.
- **Text is not bit-for-bit reproducible across batch compositions** in vLLM. A run with kills and one without can differ in text while both are valid; the guarantee is one result per request.
- **One SQLite file is one writer.** It is built for tens of workers committing hundreds of results a second, not hundreds of workers. Postgres or a sharded store would sit behind the same `Store` class.
- **Durability is against process death, not power loss** (`synchronous=NORMAL`). The job directory belongs on persistent or network storage, not the preempted machine's local disk.
- **Shares are coarse when the fleet is small.** With 2 workers and two jobs of weights 3 and 1 the split is 1 and 1 at best, corrected only by the least-served tie-break at the next change. Fair shares need a fleet several times larger than the number of active jobs.
- **A budget stops a job late by up to one tick plus the grace period**, and a job's spend includes the startup of workers that were stopped before producing anything. The budget is a cap on GPU spend, not a prediction of how many results it buys; `presafe simulate` gives that.
- **The simulator is only as good as its inputs.** Decode step, prefill and load times come from a measured run of the same model on the same GPU; with guessed values the ranking of policies is usually right and the absolute times are not. It models the decode schedule and the coordinator's bookkeeping, not the engine's memory pressure or the store's commit cost.
- **The planner trusts its measurements.** A pool whose rate changes (a new model, a throttled GPU) is re-measured only as results arrive, and a pool with no results and no `rate=` prior is left at its configured size.
- **Snapshots and KV tiers are measured only where the runbook's GPU steps have run.** Their benefit depends on disk bandwidth and on how much of the prompt is shared, and the tables say for which workload the numbers hold.
