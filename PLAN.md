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
