"""vLLM in-process backend: ``vllm.LLM`` on the worker's GPU.

A whole batch is one ``generate`` call, so a preemption notice is honoured
between batches; keep batches small enough to finish inside the grace
period, or let the lease expire and be reclaimed.

Install with ``pip install presafe[vllm]``. Options via ``--backend-opt``:

Engine: ``gpu_memory_utilization`` (default 0.9), ``max_model_len``,
``tensor_parallel_size`` (default 1), ``dtype`` (default auto),
``enable_prefix_caching`` (default true), ``max_num_seqs``.

Cold start: ``snapshot=DIR`` loads weights from a tensorizer snapshot made
by ``presafe snapshot`` (``load_format=tensorizer``); ``download_dir=DIR``
keeps Hugging Face weights on a local disk so a replacement worker does not
download them again; ``load_format`` passes any vLLM loader through.

KV cache tiers: ``kv_cache=lmcache`` offloads KV blocks through LMCache
(``kv_transfer_config`` with the ``LMCacheConnectorV1`` connector);
``kv_cpu_gb`` (default 5) is the CPU tier, ``kv_disk=DIR`` with
``kv_disk_gb`` adds a disk tier that outlives the worker process, and
``kv_chunk`` (default 256 tokens) is the block size. LMCache is configured
through environment variables set before the engine starts.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..job import Request, Result
from .base import Backend, BackendConfig, StopCheck, attribute_compute

SNAPSHOT_FILE = "snapshot.json"


def read_snapshot(path: str | Path) -> dict[str, Any]:
    """The metadata ``presafe snapshot`` wrote: model, tensorizer uri, dtype."""
    meta_path = Path(path) / SNAPSHOT_FILE
    if not meta_path.exists():
        raise FileNotFoundError(f"{path} holds no {SNAPSHOT_FILE}; make one with presafe snapshot")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def engine_kwargs(cfg: BackendConfig) -> dict[str, Any]:
    """Keyword arguments for ``vllm.LLM`` from a backend config. Pure, so it is testable."""
    model = cfg.model
    kwargs: dict[str, Any] = {
        "gpu_memory_utilization": cfg.opt("gpu_memory_utilization", 0.9),
        "tensor_parallel_size": cfg.opt("tensor_parallel_size", 1),
        "dtype": cfg.opt("dtype", "auto"),
        "enable_prefix_caching": cfg.opt("enable_prefix_caching", True),
    }
    if "max_model_len" in cfg.extra:
        kwargs["max_model_len"] = cfg.opt("max_model_len", 0)
    if "max_num_seqs" in cfg.extra:
        kwargs["max_num_seqs"] = cfg.opt("max_num_seqs", 0)
    if "download_dir" in cfg.extra:
        kwargs["download_dir"] = str(cfg.extra["download_dir"])
    if "snapshot" in cfg.extra:
        snap = read_snapshot(cfg.extra["snapshot"])
        model = model or snap["model"]
        kwargs["load_format"] = "tensorizer"
        kwargs["model_loader_extra_config"] = {"tensorizer_uri": snap["tensorizer_uri"]}
        if cfg.extra.get("dtype") is None and snap.get("dtype"):
            kwargs["dtype"] = snap["dtype"]
    elif "load_format" in cfg.extra:
        kwargs["load_format"] = str(cfg.extra["load_format"])
    if not model:
        raise ValueError("the vllm backend needs --model (or a snapshot that names one)")
    kwargs["model"] = model
    if cfg.extra.get("kv_cache") == "lmcache":
        kwargs["kv_transfer_config"] = {"kv_connector": "LMCacheConnectorV1", "kv_role": "kv_both"}
    return kwargs


def lmcache_env(cfg: BackendConfig) -> dict[str, str]:
    """Environment LMCache reads at engine start. Empty unless ``kv_cache=lmcache``."""
    if cfg.extra.get("kv_cache") != "lmcache":
        return {}
    env = {
        "LMCACHE_CHUNK_SIZE": str(cfg.opt("kv_chunk", 256)),
        "LMCACHE_LOCAL_CPU": "True",
        "LMCACHE_MAX_LOCAL_CPU_SIZE": str(cfg.opt("kv_cpu_gb", 5.0)),
    }
    if "kv_disk" in cfg.extra:
        disk = Path(str(cfg.extra["kv_disk"])).resolve()
        env["LMCACHE_LOCAL_DISK"] = disk.as_uri() + "/"
        env["LMCACHE_MAX_LOCAL_DISK_SIZE"] = str(cfg.opt("kv_disk_gb", 50.0))
    return env


class VllmBackend(Backend):
    name = "vllm"

    def __init__(self, config: BackendConfig) -> None:
        super().__init__(config)
        if not config.model and "snapshot" not in config.extra:
            raise ValueError("the vllm backend needs --model")
        self.llm = None

    def load(self) -> None:
        for k, v in lmcache_env(self.config).items():
            os.environ.setdefault(k, v)
        if "kv_disk" in self.config.extra:
            Path(str(self.config.extra["kv_disk"])).mkdir(parents=True, exist_ok=True)
        from vllm import LLM

        kwargs = engine_kwargs(self.config)
        if "kv_transfer_config" in kwargs:
            from vllm.config import KVTransferConfig

            kwargs["kv_transfer_config"] = KVTransferConfig(**kwargs["kv_transfer_config"])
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


def make_snapshot(model: str, out: Path, dtype: str = "auto", **engine: Any) -> dict[str, Any]:
    """Serialize a model with tensorizer so workers load it from local disk in one read.

    Uses vLLM's own serializer, so the snapshot matches the engine that will
    load it. Writes ``<out>/model.tensors`` and ``<out>/snapshot.json``.
    """
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.model_loader.tensorizer import TensorizerConfig, tensorize_vllm_model

    out.mkdir(parents=True, exist_ok=True)
    uri = str((out / "model.tensors").resolve())
    t0 = time.perf_counter()
    tensorize_vllm_model(
        EngineArgs(model=model, dtype=dtype, **engine), TensorizerConfig(tensorizer_uri=uri)
    )
    meta = {
        "model": model,
        "tensorizer_uri": uri,
        "dtype": dtype,
        "created_at": time.time(),
        "serialize_s": time.perf_counter() - t0,
    }
    (out / SNAPSHOT_FILE).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta
