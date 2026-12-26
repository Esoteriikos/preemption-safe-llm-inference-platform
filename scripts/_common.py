"""Shared pieces for the measurement scripts: argument parsing, machine info, tables."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from presafe.backends.base import BackendConfig  # noqa: E402
from presafe.cli import main as presafe_main  # noqa: E402


def add_backend_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--backend", default="vllm", help="vllm (default) or vllm-server")
    p.add_argument("--model", help="model name or path")
    p.add_argument("--backend-opt", action="append", default=[], metavar="KEY=VALUE")


def backend_from_args(args: argparse.Namespace) -> BackendConfig:
    extra = dict(opt.split("=", 1) for opt in args.backend_opt)
    return BackendConfig(name=args.backend, model=args.model, extra=extra)


def _run(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(
            cmd, capture_output=True, text=True, check=True, timeout=30
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None


def machine_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "python": sys.version.split()[0],
        "commit": _run(["git", "rev-parse", "--short", "HEAD"]),
        "gpu": _run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]),
    }
    try:
        import vllm  # type: ignore

        info["vllm"] = vllm.__version__
    except ImportError:
        info["vllm"] = None
    try:
        import torch  # type: ignore

        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
    except ImportError:
        pass
    return info


def gen_requests(path: Path, count: int, min_tokens: int, max_tokens: int, seed: int) -> None:
    rc = presafe_main(
        [
            "gen",
            "--count",
            str(count),
            "--out",
            str(path),
            "--min-tokens",
            str(min_tokens),
            "--max-tokens",
            str(max_tokens),
            "--seed",
            str(seed),
        ]
    )
    if rc != 0:
        raise SystemExit("could not write the request file")


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, indent=1)
        fh.write("\n")


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    def cell(v: Any) -> str:
        if isinstance(v, float):
            return f"{v:.1f}"
        return "" if v is None else str(v)

    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]
    return "\n".join(out)


def parse_intervals(text: str) -> list[float | None]:
    out: list[float | None] = []
    for part in text.split(","):
        part = part.strip().lower()
        out.append(None if part in ("none", "off", "0", "inf") else float(part))
    return out
