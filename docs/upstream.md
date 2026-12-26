# Fixes worth sending upstream

Described here for the repository owner to send. Neither has been filed.

## vLLM: a stop check for `LLM.generate`

**Project:** vllm-project/vllm. **Area:** the offline `LLM` API (`vllm/entrypoints/llm.py`).

**Problem.** `LLM.generate(prompts, sampling_params)` runs the whole batch to completion. The
engine underneath can abort a request between decode steps (`LLMEngine.abort_request`), but
the offline API gives the caller no hook to reach that point: a caller who receives a
preemption notice can only wait for the batch to finish or kill the process and lose it. In
this project the `vllm` backend therefore honours a notice between batches only, and the
runbook keeps batches shorter than the grace period. The `vllm-server` backend does not have
the problem, because the server schedules continuously and an HTTP client can simply stop.

**Proposed change.** An optional `should_stop: Callable[[], bool] | None = None` argument on
`LLM.generate` (and `LLM.chat`), checked once per engine step inside the `_run_engine` loop.
When it returns true, the engine aborts the still-running requests and `generate` returns the
outputs finished so far, each with `finish_reason="abort"`, so a caller can commit the
finished sequences and release the rest. No behaviour changes when the argument is omitted.

**Sketch.**

```python
def _run_engine(self, *, use_tqdm, should_stop=None):
    outputs = []
    while self.llm_engine.has_unfinished_requests():
        if should_stop is not None and should_stop():
            self.llm_engine.abort_request(self.llm_engine.get_unfinished_request_ids())
            break
        for output in self.llm_engine.step():
            if output.finished:
                outputs.append(output)
    return sorted(outputs, key=lambda o: int(o.request_id))
```

**Test.** A `should_stop` that returns true after N steps must return at most the outputs
finished by then, with no request left in the engine (`has_unfinished_requests()` false), and
a following `generate` must work normally.

## LMCache: `max_local_cpu_size` is required even when `local_cpu` is off

**Project:** LMCache/LMCache. **Area:** configuration (`lmcache/v1/config.py`).

**Problem.** With `local_cpu: false` (disk tier only, or a remote tier only), configuration
still fails unless `max_local_cpu_size` is set to a positive number, because the check that
the CPU buffer size is positive runs before the check of whether the CPU tier is enabled. A
user who turns the CPU tier off and removes its size, as the option names suggest, gets an
error about a tier they are not using. This project's `lmcache_env` sets the size whenever
LMCache is on, which hides the problem but means a disk-only deployment still reserves a CPU
buffer.

**Proposed change.** Validate `max_local_cpu_size > 0` only when `local_cpu` is true (or when
a remote tier needs the CPU buffer as its staging area, which the validator can say in its
message). Default the size to 0 when the CPU tier is off.

**Test.** `LMCacheEngineConfig(local_cpu=False, local_disk="file:///tmp/kv/", max_local_disk_size=1)`
constructs without `max_local_cpu_size`; `local_cpu=True` without a size still raises.
