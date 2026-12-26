"""vLLM in-process backend: ``vllm.LLM`` on the worker's GPU.

A whole batch is one ``generate`` call, so a preemption notice is honoured
between batches; keep batches small enough to finish inside the grace
period, or let the lease expire and be reclaimed.

Install with ``pip install presafe[vllm]``. Options via ``--backend-opt``:
``gpu_memory_utilization`` (default 0.9), ``max_model_len``,
``tensor_parallel_size`` (default 1), ``dtype`` (default auto),
``enable_prefix_caching`` (default true).
"""

from __future__ import annotations

import time
from collections.abc import Iterator

from ..job import Request, Result
from .base import Backend, BackendConfig, StopCheck, attribute_compute


class VllmBackend(Backend):
    name = "vllm"

    def __init__(self, config: BackendConfig) -> None:
        super().__init__(config)
        if not config.model:
            raise ValueError("the vllm backend needs --model")
        self.model_name = config.model
        self.llm = None

    def load(self) -> None:
        from vllm import LLM

        cfg = self.config
        kwargs = {
            "model": self.model_name,
            "gpu_memory_utilization": cfg.opt("gpu_memory_utilization", 0.9),
            "tensor_parallel_size": cfg.opt("tensor_parallel_size", 1),
            "dtype": cfg.opt("dtype", "auto"),
            "enable_prefix_caching": cfg.opt("enable_prefix_caching", True),
        }
        if "max_model_len" in cfg.extra:
            kwargs["max_model_len"] = cfg.opt("max_model_len", 0)
        self.llm = LLM(**kwargs)

    def generate(self, requests: list[Request], should_stop: StopCheck) -> Iterator[Result]:
        from vllm import SamplingParams

        assert self.llm is not None, "call load() first"
        if should_stop():
            return
        params = [
            SamplingParams(
                max_tokens=r.max_tokens,
                temperature=float(r.params.get("temperature", 0.0)),
                top_p=float(r.params.get("top_p", 1.0)),
                seed=r.params.get("seed"),
                stop=r.params.get("stop"),
            )
            for r in requests
        ]
        t0 = time.perf_counter()
        outputs = self.llm.generate([r.prompt for r in requests], params, use_tqdm=False)
        wall = time.perf_counter() - t0
        tokens = {r.id: len(o.outputs[0].token_ids) for r, o in zip(requests, outputs, strict=True)}
        shares = attribute_compute(requests, tokens, wall)
        for r, o in zip(requests, outputs, strict=True):
            c = o.outputs[0]
            yield Result(
                id=r.id,
                text=c.text,
                tokens=len(c.token_ids),
                finish_reason=c.finish_reason or "length",
                compute_s=shares[r.id],
            )

    def close(self) -> None:
        self.llm = None
