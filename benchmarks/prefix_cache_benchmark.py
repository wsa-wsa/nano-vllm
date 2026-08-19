#!/usr/bin/env python3
"""Balanced, process-isolated Legacy/Prefix-cache performance benchmark.

The parent uses an ABBA process order for every workload.  Each child loads a
fresh engine, warms the exact workload with disjoint Prompt IDs, then reports
CUDA-synchronized wall times.  Model load and CUDA graph capture are excluded.
"""

from __future__ import annotations

import argparse
import atexit
import json
from pathlib import Path
import statistics
import subprocess
import sys
from time import perf_counter

from benchmark_common import (
    child_environment,
    install_dynamic_distributed_port,
    json_digest,
    make_prompts,
    percentile,
)


DEFAULT_WORKLOADS = (
    ("same_wave_shared", 4, 259),
    ("same_wave_shared", 5, 259),
    ("same_wave_shared", 8, 259),
    ("completed_partial_reuse", 4, 200),
    ("no_share", 4, 259),
)


def child(args: argparse.Namespace) -> None:
    import torch

    from nanovllm import LLM, SamplingParams

    install_dynamic_distributed_port()

    class Greedy:
        def __call__(self, logits, _temperatures):
            return logits.argmax(dim=-1)

    llm = None
    try:
        budget = max(1200, args.fanout * args.prompt_tokens + 32)
        llm = LLM(
            args.model,
            enforce_eager=args.eager,
            tensor_parallel_size=1,
            enable_prefix_cache=args.mode == "prefix",
            prefix_coalescing_min_tokens=args.coalescing_min_tokens,
            prefix_coalescing_min_saved_tokens=args.min_saved_tokens,
            max_model_len=max(512, args.prompt_tokens + 16),
            max_num_batched_tokens=budget,
            max_num_prefill_tokens=budget,
            max_num_seqs=max(8, args.fanout + 2),
            gpu_memory_utilization=args.gpu_memory_utilization,
        )
        llm.model_runner.sampler = Greedy()
        sampling = SamplingParams(
            temperature=1.0,
            max_tokens=1,
            ignore_eos=True,
        )
        active: dict[str, int] | None = None
        original_call = llm.model_runner.call

        def instrumented_call(method_name, *call_args):
            nonlocal active
            if active is not None and method_name in {"run", "run_batch"}:
                if method_name == "run":
                    sequences, is_prefill = call_args
                    if is_prefill:
                        active["query_tokens"] += sum(
                            seq.num_scheduled_tokens for seq in sequences
                        )
                        active["prefill_calls"] += 1
                else:
                    batch = call_args[0]
                    if batch.is_prefill:
                        active["query_tokens"] += sum(
                            plan.query_token_count for plan in batch.sequences
                        )
                        active["prefill_calls"] += 1
                    active["cow_actions"] += len(batch.cow_actions)
            return original_call(method_name, *call_args)

        llm.model_runner.call = instrumented_call

        def drive(prompts: list[list[int]]) -> tuple[float, list[list[int]], int]:
            for prompt in prompts:
                llm.add_request(prompt, sampling)
            torch.cuda.synchronize()
            started = perf_counter()
            outputs: dict[int, list[int]] = {}
            steps = 0
            while not llm.is_finished():
                finished, _ = llm.step()
                steps += 1
                for sequence_id, tokens in finished:
                    outputs[sequence_id] = list(tokens)
            torch.cuda.synchronize()
            elapsed_ms = (perf_counter() - started) * 1000
            return elapsed_ms, [outputs[key] for key in sorted(outputs)], steps

        def run_round(round_id: int):
            nonlocal active
            prompts = make_prompts(
                args.scenario,
                args.fanout,
                args.prompt_tokens,
                round_id,
            )
            active = {"query_tokens": 0, "prefill_calls": 0, "cow_actions": 0}
            if args.scenario == "completed_partial_reuse":
                first_ms, first_outputs, first_steps = drive(prompts[:1])
                rest_ms, rest_outputs, rest_steps = drive(prompts[1:])
                elapsed_ms = first_ms + rest_ms
                outputs = first_outputs + rest_outputs
                steps = first_steps + rest_steps
            else:
                elapsed_ms, outputs, steps = drive(prompts)
            stats = active
            active = None
            return elapsed_ms, outputs, steps, stats

        for warmup_id in range(args.warmups):
            run_round(10_000 + warmup_id)

        samples = []
        outputs = []
        query_tokens = []
        cow_actions = []
        prefill_calls = []
        steps = []
        for round_id in range(args.repeats):
            elapsed_ms, result, step_count, stats = run_round(round_id)
            samples.append(elapsed_ms)
            outputs.append(result)
            query_tokens.append(stats["query_tokens"])
            cow_actions.append(stats["cow_actions"])
            prefill_calls.append(stats["prefill_calls"])
            steps.append(step_count)

        print(json.dumps({
            "mode": args.mode,
            "scenario": args.scenario,
            "fanout": args.fanout,
            "prompt_tokens": args.prompt_tokens,
            "samples_ms": samples,
            "median_ms": statistics.median(samples),
            "query_tokens": sorted(set(query_tokens)),
            "cow_actions": sorted(set(cow_actions)),
            "prefill_calls": sorted(set(prefill_calls)),
            "steps": sorted(set(steps)),
            "output_sha256": json_digest(outputs),
            "environment": {
                "gpu": torch.cuda.get_device_name(0),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "eager": args.eager,
            },
        }, sort_keys=True))
    finally:
        if llm is not None:
            atexit.unregister(llm.exit)
            llm.exit()


def run_child(
    args: argparse.Namespace,
    mode: str,
    workload: tuple[str, int, int],
) -> dict:
    scenario, fanout, prompt_tokens = workload
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--child",
        "--model", args.model,
        "--mode", mode,
        "--scenario", scenario,
        "--fanout", str(fanout),
        "--prompt-tokens", str(prompt_tokens),
        "--repeats", str(args.repeats),
        "--warmups", str(args.warmups),
        "--coalescing-min-tokens", str(args.coalescing_min_tokens),
        "--min-saved-tokens", str(args.min_saved_tokens),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
    ]
    if args.eager:
        command.append("--eager")
    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        env=child_environment(),
    )
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    return json.loads(lines[-1])


def parent(args: argparse.Namespace) -> None:
    workloads = (
        tuple(
            (parts[0], int(parts[1]), int(parts[2]))
            for value in args.workload
            for parts in (value.split(":"),)
        )
        if args.workload
        else DEFAULT_WORKLOADS
    )
    report = {
        "method": {
            "process_order": ["legacy", "prefix", "prefix", "legacy"],
            "repeats_per_process": args.repeats,
            "warmups_per_process": args.warmups,
            "timing": "CUDA-synchronized wall clock; engine load excluded",
            "coalescing_min_tokens": args.coalescing_min_tokens,
            "min_saved_tokens": args.min_saved_tokens,
            "eager": args.eager,
        },
        "workloads": {},
    }
    for workload in workloads:
        results = {"legacy": [], "prefix": []}
        for mode in ("legacy", "prefix", "prefix", "legacy"):
            result = run_child(args, mode, workload)
            results[mode].append(result)
        summary = {}
        for mode, mode_results in results.items():
            samples = [
                sample
                for result in mode_results
                for sample in result["samples_ms"]
            ]
            summary[mode] = {
                "median_ms": statistics.median(samples),
                "p25_ms": percentile(samples, 0.25),
                "p75_ms": percentile(samples, 0.75),
                "samples_ms": samples,
                "query_tokens": sorted({
                    value
                    for result in mode_results
                    for value in result["query_tokens"]
                }),
                "cow_actions": sorted({
                    value
                    for result in mode_results
                    for value in result["cow_actions"]
                }),
                "output_sha256": sorted({
                    result["output_sha256"] for result in mode_results
                }),
            }
        legacy_ms = summary["legacy"]["median_ms"]
        prefix_ms = summary["prefix"]["median_ms"]
        summary["prefix_speedup"] = legacy_ms / prefix_ms
        summary["outputs_match"] = (
            summary["legacy"]["output_sha256"]
            == summary["prefix"]["output_sha256"]
        )
        key = f"{workload[0]}:fanout={workload[1]}:prompt={workload[2]}"
        report["workloads"][key] = summary
        print(json.dumps({
            "completed": key,
            "legacy_ms": legacy_ms,
            "prefix_ms": prefix_ms,
            "speedup": summary["prefix_speedup"],
            "outputs_match": summary["outputs_match"],
        }, sort_keys=True), flush=True)
    print("FINAL_JSON " + json.dumps(report, sort_keys=True))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", choices=("legacy", "prefix"))
    parser.add_argument(
        "--scenario",
        choices=("same_wave_shared", "completed_partial_reuse", "no_share"),
    )
    parser.add_argument("--fanout", type=int)
    parser.add_argument("--prompt-tokens", type=int)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--coalescing-min-tokens", type=int, default=256)
    parser.add_argument("--min-saved-tokens", type=int, default=1024)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument(
        "--workload",
        action="append",
        help="parent workload as scenario:fanout:prompt_tokens; repeatable",
    )
    args = parser.parse_args()
    if args.child and (
        args.mode is None
        or args.scenario is None
        or args.fanout is None
        or args.prompt_tokens is None
    ):
        parser.error("child mode requires mode, scenario, fanout and Prompt size")
    return args


if __name__ == "__main__":
    parsed = parse_args()
    if parsed.child:
        child(parsed)
    else:
        parent(parsed)
