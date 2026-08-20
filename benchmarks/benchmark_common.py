"""Small helpers shared by the process-isolated CUDA benchmarks."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import socket


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    weight = index - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def make_prompts(
    scenario: str,
    fanout: int,
    prompt_tokens: int,
    round_id: int,
) -> list[list[int]]:
    pattern = [872, 198, 9707, 0] * ((prompt_tokens + 3) // 4)
    tails = tuple(100 + index for index in range(fanout))
    if scenario in {"same_wave_shared", "completed_partial_reuse"}:
        common = [20_000 + round_id] + pattern[:prompt_tokens - 2]
        prompts = [common + [tail] for tail in tails]
    elif scenario == "no_share":
        prompts = [
            [30_000 + round_id * fanout + index]
            + pattern[:prompt_tokens - 2]
            + [tail]
            for index, tail in enumerate(tails)
        ]
    else:
        raise ValueError(f"unknown scenario: {scenario}")
    if any(len(prompt) != prompt_tokens for prompt in prompts):
        raise AssertionError("benchmark generated a malformed Prompt")
    return prompts


def install_dynamic_distributed_port() -> int:
    """Replace the Runner's fixed rank-zero rendezvous with a free local port."""

    import torch.distributed as dist

    rendezvous = socket.socket()
    rendezvous.bind(("127.0.0.1", 0))
    port = rendezvous.getsockname()[1]
    rendezvous.close()
    original_init = dist.init_process_group

    def dynamic_init(backend, init_method=None, *positional, **kwargs):
        return original_init(
            backend,
            f"tcp://127.0.0.1:{port}",
            *positional,
            **kwargs,
        )

    dist.init_process_group = dynamic_init
    return port


def child_environment(source_root: str | Path | None = None) -> dict[str, str]:
    environment = dict(os.environ)
    environment.update({
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(
            Path(source_root).resolve()
            if source_root is not None
            else Path(__file__).resolve().parents[1]
        ),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    })
    return environment


def json_digest(value) -> str:
    payload = json.dumps(value, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()
