"""transformers backend: a real model on CPU (or any torch device).

Meant to prove the whole path with a small model (``gpt2``,
``Qwen/Qwen2.5-0.5B-Instruct``) on a machine without a GPU. Requests in a
batch are padded on the left and decoded together; a ``should_stop`` check
runs after every decode step through a stopping criterion, so a preemption
notice ends the batch within one step. Sequences that were still running
at that point are not yielded.

Install with ``pip install presafe[transformers]``.
"""

from __future__ import annotations

import time
from collections.abc import Iterator

from ..job import Request, Result
from .base import Backend, BackendConfig, StopCheck, attribute_compute


class TransformersBackend(Backend):
    name = "transformers"

    def __init__(self, config: BackendConfig) -> None:
        super().__init__(config)
        self.model_name = config.model or "gpt2"
        self.device = config.device
        self.model = None
        self.tokenizer = None

    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(int(self.config.extra.get("threads", torch.get_num_threads())))
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name, torch_dtype=torch.float32
        )
        self.model.to(self.device)
        self.model.eval()

    def generate(self, requests: list[Request], should_stop: StopCheck) -> Iterator[Result]:
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        assert self.model is not None and self.tokenizer is not None, "call load() first"
        tok = self.tokenizer
        stopped = False

        class StopOnRequest(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):  # type: ignore[override]
                nonlocal stopped
                if should_stop():
                    stopped = True
                    return torch.ones(input_ids.shape[0], dtype=torch.bool)
                return torch.zeros(input_ids.shape[0], dtype=torch.bool)

        max_new = max(r.max_tokens for r in requests)
        first = requests[0].params
        do_sample = float(first.get("temperature", 0.0)) > 0
        gen_kwargs = {
            "max_new_tokens": max_new,
            "do_sample": do_sample,
            "pad_token_id": tok.pad_token_id,
            "stopping_criteria": StoppingCriteriaList([StopOnRequest()]),
        }
        if do_sample:
            gen_kwargs["temperature"] = float(first["temperature"])
            if "top_p" in first:
                gen_kwargs["top_p"] = float(first["top_p"])
            if "seed" in first:
                torch.manual_seed(int(first["seed"]))

        enc = tok([r.prompt for r in requests], return_tensors="pt", padding=True)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        prompt_len = enc["input_ids"].shape[1]
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(**enc, **gen_kwargs)
        wall = time.perf_counter() - t0

        finished: list[tuple[Request, list[int], str]] = []
        tokens: dict[str, int] = {}
        for i, r in enumerate(requests):
            new = out[i, prompt_len:].tolist()
            eos = tok.eos_token_id
            if eos in new:
                new = new[: new.index(eos)]
                reason = "eos"
            elif len(new) >= r.max_tokens:
                new = new[: r.max_tokens]
                reason = "length"
            elif stopped:
                continue  # unfinished at the stop: not committed
            else:
                reason = "length"
            new = new[: r.max_tokens]
            tokens[r.id] = len(new)
            finished.append((r, new, reason))
        shares = attribute_compute(requests, tokens, wall)
        for r, new, reason in finished:
            yield Result(
                id=r.id,
                text=tok.decode(new, skip_special_tokens=True),
                tokens=len(new),
                finish_reason=reason,
                compute_s=shares[r.id],
            )
