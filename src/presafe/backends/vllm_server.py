"""vLLM server backend: an OpenAI-compatible ``/v1/completions`` endpoint.

Use it when the GPU runs ``vllm serve <model>`` and workers are separate
processes, possibly on other machines. Each request in the batch is sent
concurrently, so the server batches them itself; a result is yielded as
each response returns, and the stop check is honoured between requests.

Options via ``--backend-opt``: ``url`` (default http://127.0.0.1:8000/v1),
``timeout_s`` (default 600), ``api_key`` (optional bearer token).
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..job import Request, Result
from .base import Backend, BackendConfig, StopCheck


class VllmServerBackend(Backend):
    name = "vllm-server"

    def __init__(self, config: BackendConfig) -> None:
        super().__init__(config)
        self.url = str(config.opt("url", "http://127.0.0.1:8000/v1")).rstrip("/")
        self.timeout_s = config.opt("timeout_s", 600.0)
        self.api_key = config.extra.get("api_key")
        self.model_name = config.model

    def _post(self, path: str, body: dict) -> dict:
        data = json.dumps(body).encode()
        req = urllib.request.Request(
            f"{self.url}{path}", data=data, headers={"Content-Type": "application/json"}
        )
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read())

    def load(self) -> None:
        """Resolve the model name from the server if none was given, and check it is up."""
        req = urllib.request.Request(f"{self.url}/models")
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            models = json.loads(resp.read()).get("data", [])
        if not self.model_name:
            if not models:
                raise RuntimeError(f"{self.url} serves no models; pass --model")
            self.model_name = models[0]["id"]

    def _one(self, r: Request) -> Result:
        body = {
            "model": self.model_name,
            "prompt": r.prompt,
            "max_tokens": r.max_tokens,
            "temperature": float(r.params.get("temperature", 0.0)),
            "top_p": float(r.params.get("top_p", 1.0)),
        }
        if "seed" in r.params:
            body["seed"] = int(r.params["seed"])
        if "stop" in r.params:
            body["stop"] = r.params["stop"]
        t0 = time.perf_counter()
        out = self._post("/completions", body)
        wall = time.perf_counter() - t0
        choice = out["choices"][0]
        tokens = int(out.get("usage", {}).get("completion_tokens", 0))
        return Result(
            id=r.id,
            text=choice.get("text", ""),
            tokens=tokens,
            finish_reason=choice.get("finish_reason") or "length",
            compute_s=wall,
        )

    def generate(self, requests: list[Request], should_stop: StopCheck) -> Iterator[Result]:
        if should_stop():
            return
        with ThreadPoolExecutor(max_workers=len(requests)) as pool:
            futures = [pool.submit(self._one, r) for r in requests]
            for fut in as_completed(futures):
                if should_stop():
                    for f in futures:
                        f.cancel()
                    return
                yield fut.result()
