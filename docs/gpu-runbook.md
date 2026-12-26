# GPU runbook

The commands that fill the README results tables, in order. Each needs a CUDA machine with vLLM installed (`uv sync --group dev --extra vllm`). Times are for one 24 GB GPU (an A10G or L4 class card) and `Qwen/Qwen2.5-7B-Instruct`; a 0.5B model runs each step in a fraction of the time and is fine for a first pass. Commit the JSON files under `results/` and copy the printed numbers into the README row named for each step.

Before the first step:

```
uv run pytest -m gpu            # end-to-end run, kill and resume with vLLM; about 5 minutes
```

## 1. One result per request under random kills

Fills: README, "Exactly one result per request under random kills". About 40 minutes.

```
uv run presafe gen --count 10000 --out requests.jsonl
uv run presafe run --job jobs/chaos --requests requests.jsonl --workers 2 \
    --model Qwen/Qwen2.5-7B-Instruct --batch-size 16 --lease-s 60 \
    --chaos-mean-s 60 --chaos-hard-fraction 0.5 --grace-s 30 --json > results/chaos_10k.json
uv run presafe results --job jobs/chaos
```

Row: `done`, `results`, `total - result rows`, `pending + leased`, `kills_soft / kills_hard`, `workers_total`, `wasted_s` from the JSON; the GPU from `nvidia-smi`; the commit from `git rev-parse --short HEAD`. Two workers on one GPU need `--backend-opt gpu_memory_utilization=0.45` each, or run with `--workers 1`.

After this run, `uv run presafe trace --job jobs/chaos --out results/chaos_10k_kills.csv` records the kills it saw; `--chaos-trace results/chaos_10k_kills.csv` replays them in later runs and in `presafe simulate`, and the measured `startup_s` and tokens per second from `presafe status --json` calibrate the simulator (`--startup-s`, `--per-token-s`) for the README's predicted-cost table on this model and GPU.

## 2. Platform against the baseline

Fills: README, "Against the baseline: one process that restarts from scratch". About 2 hours; the `60` row's baseline may hit the 1 hour timeout, which is itself the result.

```
uv run python scripts/compare_baseline.py --model Qwen/Qwen2.5-7B-Instruct \
    --requests 2000 --workers 1 --chaos-mean-s none,600,180,60 \
    --out results/baseline_comparison.json
```

The script prints the table rows in README order.

## 3. Checkpoint policy sweep

Fills: README, "Checkpoint policy: batch size and lease length". About 3 hours (nine runs).

```
uv run python scripts/policy_sweep.py --model Qwen/Qwen2.5-7B-Instruct --requests 2000 \
    --workers 2 --chaos-mean-s 120 --batch-sizes 4,16,64 --leases 15,60,240 \
    --out results/policy_sweep.json
```

Two workers on one GPU: add `--backend-opt gpu_memory_utilization=0.45`.

## 4. Prefix grouping

Fills: README, "Prefix grouping". About 40 minutes (two runs of 2,000 requests with 2 KB shared prefixes).

```
uv run python scripts/prefix_grouping.py --model Qwen/Qwen2.5-7B-Instruct --requests 2000 \
    --workers 1 --prefix-groups 16 --prefix-chars 2048 --out results/prefix_grouping.json
```

With one worker the gain comes from prefix cache locality inside the engine (fewer evictions between batches); with `--workers 2` on two GPUs it also shows the cross-worker effect.

## 5. Deadline-aware pools

Fills: README, "Deadline-aware pools: spot and on-demand GPUs". Needs at least two GPUs: one or more serving as the spot pool (`vllm serve` on each) and one as the on-demand pool. About 1.5 hours for the three runs.

```
for D in none 1800 900; do
  uv run presafe gen --count 4000 --out requests.jsonl
  uv run presafe run --job jobs/pools_$D --requests requests.jsonl --backend vllm-server \
      --pool "spot:workers=2,max_workers=4,price=0.6,chaos_mean_s=600,opt.url=http://spot-1:8001/v1" \
      --pool "ondemand:workers=0,max_workers=1,price=2.4,opt.url=http://ondemand-1:8101/v1" \
      $( [ $D = none ] || echo --deadline-s $D ) --replan-s 60 --json > results/pools_$D.json
done
```

Row: the final counts are the last entry of `plans` in the JSON, `finished` from `wall_s`, `deadline_met` from the last plan, `wasted_fraction`, `cost`, and the number of entries in `plans` whose `changed` is not empty. Set the prices to the provider's current spot and on-demand prices for the GPU used, and `chaos_mean_s` to the observed spot lifetime (or leave kills to the provider and drop it).

## 6. Cold start from a model snapshot

Fills: README, "Cold start from a model snapshot". One GPU; about 30 minutes, most of it the first serialization.

```
uv run presafe snapshot --model Qwen/Qwen2.5-7B-Instruct --out models/qwen7b-snap
uv run python scripts/cold_start.py --model Qwen/Qwen2.5-7B-Instruct \
    --snapshot models/qwen7b-snap --restarts 4 --out results/cold_start.json
```

The script runs a small job four times with a hard kill of the single worker after its first batch, once with the weights from the Hugging Face cache and once from the snapshot, and prints both rows: mean worker startup (process start to model loaded, from the `workers` table) and time to the first committed result.

## 7. KV cache tiers

Fills: README, "KV cache tiers across GPU, CPU memory and disk". One GPU, 20 GB of free host memory and 200 GB of local disk; LMCache installed (`uv pip install lmcache`). About 1 hour.

```
uv run python scripts/kv_tiers.py --model Qwen/Qwen2.5-7B-Instruct --requests 2000 \
    --prefix-groups 16 --prefix-chars 2048 --kv-cpu-gb 20 --kv-disk models/kv --kv-disk-gb 200 \
    --out results/kv_tiers.json
```

The script runs the prefix-grouped job three times with one hard kill of the worker in each, with no offloading, with the CPU tier, and with the CPU and disk tiers, and prints the rows. "Prefill s saved after restart" is the drop in the first batch's time after the kill against the GPU-only row.

## 8. Fair shares and budgets

Fills: README, "Fair shares and budgets across jobs". One GPU shared by the fleet's workers (`gpu_memory_utilization` split accordingly), or one GPU per worker with `--backend vllm-server`. About 1 hour.

```
uv run presafe gen --count 2000 --out ann.jsonl --seed 1
uv run presafe gen --count 2000 --out bob.jsonl --seed 2
uv run presafe submit ann.jsonl --job jobs/ann3 --owner ann --weight 3
uv run presafe submit bob.jsonl --job jobs/bob1 --owner bob --weight 1
uv run presafe fleet --job jobs/ann3 --job jobs/bob1 --workers 4 --model Qwen/Qwen2.5-7B-Instruct \
    --backend-opt gpu_memory_utilization=0.22 --json > results/fleet_weights.json
uv run presafe submit ann.jsonl --job jobs/ann_capped --owner ann --budget-usd 2
uv run presafe submit bob.jsonl --job jobs/bob_free --owner bob
uv run presafe fleet --job jobs/ann_capped --job jobs/bob_free --workers 2 --model Qwen/Qwen2.5-7B-Instruct \
    --backend-opt gpu_memory_utilization=0.45 --json > results/fleet_budget.json
```

Row: from `history`, the two jobs' `spent_usd` at the last entry where both `done` values are below their totals (the share while both ran); from `jobs`, `spent_usd`, `budget_usd`, `finished` and `budget_exhausted`.

## After the runs

Commit the JSON files under `results/`, the README rows and the matching section of `docs/writeup.md` in one `docs/` PR.
