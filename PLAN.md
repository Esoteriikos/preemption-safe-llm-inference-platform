# Plan: preemption-safe-llm-inference-platform

From the roadmap in `Github_Updates/github-roadmap.md`. Standards in `Github_Updates/projects/STANDARDS.md`.

### System A: `preemption-safe-llm-inference-platform` (build first)

**Question:** how cheaply can a million requests finish when GPUs keep disappearing?

**Parts:** API and job queue, scheduler, vLLM workers, checkpoint store, cache tiers, cost and progress dashboard.

| Level | Features |
|---|---|
| 1 Works | Upload requests and download results; job queue; resume after a worker dies |
| 2 Measured | No lost or duplicated results; live progress and cost; fault injection that kills workers at random |
| 3 Hard part | Deadline-aware choice of cheap or fast GPUs; grouping requests that share a prompt; model snapshots for faster cold start; KV cache across GPU, memory and disk |
| 4 Proven | Budgets and fair shares for several users; interruption simulator; report on where it loses |

- **Hard problem:** what to save, and how often, so checkpointing costs less than the work it protects.
- **Baseline:** an ordinary vLLM batch run that restarts after each interruption.
- **Done when:** cost, completion time and wasted GPU work are reported against the baseline, and random worker kills lose no result and count none twice.
- **Needs:** one GPU for levels 1 and 2. Interruptions can be simulated by killing processes; real multi-GPU results need rented machines.

## Status

Level 1 of 4 built on 2026-12-26, PR-merged to `main`: `submit`, `run`, `resume`, `status`, `results`, `worker`, `gen` and `baseline` commands; SQLite queue and checkpoint store; vLLM backends (in-process and server); chaos mode; CI with ruff and pytest on Linux and Windows (58 tests, the chaos test at 1,500 requests). The 10,000-request chaos test passes with the test double (`pytest --runslow tests/test_chaos.py`).

Level 2: the baseline and the two measurement scripts (`scripts/compare_baseline.py`, `scripts/policy_sweep.py`) are in place; the README results tables carry headers and commands and wait for a run on a GPU machine. Deadline-aware scheduling is deferred to level 3 as planned.

## Decisions

- **Checkpoint unit at levels 1 and 2 is one finished request.** Per-token or partial-sequence checkpoints (saving KV state) are level 3; they need engine support that vLLM's offline API does not expose.
- **First commit wins a lease expiry race.** A late result is rejected and counted as wasted. Last-writer-wins was rejected because an exported result could change under the reader.
- **The coordinator registers a worker at spawn time, not the worker itself.** Found by the 10k chaos test: a worker hard-killed during interpreter startup never registered and went unbilled. Startup time is part of the cost of a preemption and must be counted.
- **Soft kill = signal plus a stop flag in the state file.** A console signal is not always deliverable (no console, other platform), so the worker's lease-renewal thread also polls the flag. Either path ends the batch at the next decode step.
- **Wasted work is billed worker time minus compute attributed to accepted results**, with startup and rejected results broken out. An estimate from lease timing was rejected: it cannot see work lost inside a hard-killed process.
- **Chaos kills follow a seeded Poisson schedule with a hard-kill fraction and an optional kill cap.** The cap exists so tests can inject exactly N kills on a slow machine and still expect completion.
- **The baseline keeps results in memory until the end.** That is what a plain `llm.generate(all_prompts)` script does; writing results incrementally would already be half of this project.
- **What the plan got wrong.** "No lost or duplicated results" and "fault injection" were listed under level 2 but are the core of level 1: `resume` cannot be tested without them. Level 2 is the measurement against the baseline. The plan's "Needs: one GPU for levels 1 and 2" holds: the numbers require a GPU run; everything else is built and tested with a test double under `tests/`.
