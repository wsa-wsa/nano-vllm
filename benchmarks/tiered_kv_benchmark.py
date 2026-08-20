#!/usr/bin/env python3
"""Process-isolated GPU/pinned-CPU KV materialization benchmark.

Each workload uses an adaptive sandwich around a forced-restore versus
forced-recompute ABBA comparison. Model load, warmup, and (for
``restore_only``) producer plus D2H setup are excluded. ``lifecycle`` includes
producer, D2H, GPU drop, and follower.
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


DEFAULT_MODEL = str(
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots"
    / "c1899de289a04d12100db370d81485cdf75e47ca"
)
PROCESS_ORDER = (
    "adaptive",
    "forced_restore",
    "forced_recompute",
    "forced_recompute",
    "forced_restore",
    "adaptive",
)
SCENARIOS = ("restore_only", "lifecycle")


def _empty_stats() -> dict:
    return {
        "phase": "setup",
        "query_tokens": {"producer": 0, "follower": 0},
        "prefill_calls": {"producer": 0, "follower": 0},
        "transfer_counts": {"d2h": 0, "h2d": 0},
        "transfer_bytes": {"d2h": 0, "h2d": 0},
    }


def child(args: argparse.Namespace) -> None:
    import torch

    from nanovllm import LLM, SamplingParams
    from nanovllm.engine.kv_materialization import (
        MaterializationDecision,
        MaterializationKind,
        MaterializationReason,
    )

    install_dynamic_distributed_port()

    class Greedy:
        def __call__(self, logits, _temperatures):
            return logits.argmax(dim=-1)

    llm = None
    active: dict | None = None
    try:
        budget = max(512, args.prompt_tokens + 16)
        llm = LLM(
            args.model,
            enforce_eager=args.eager,
            tensor_parallel_size=1,
            enable_prefix_cache=True,
            prefix_coalescing_min_tokens=args.coalescing_min_tokens,
            prefix_coalescing_min_saved_tokens=args.min_saved_tokens,
            max_model_len=budget,
            max_num_batched_tokens=budget,
            max_num_prefill_tokens=budget,
            max_num_seqs=4,
            gpu_memory_utilization=args.gpu_memory_utilization,
            cpu_kv_cache_bytes=int(args.cpu_kv_cache_mib * 2**20),
            cpu_kv_cache_max_inflight_transfers=args.max_inflight_transfers,
        )
        llm.model_runner.sampler = Greedy()
        sampling = SamplingParams(
            temperature=1.0,
            max_tokens=1,
            ignore_eos=True,
        )
        manager = llm.scheduler.block_manager
        policy = llm.scheduler.materialization_policy
        pool = manager.pinned_kv_pool
        if pool is None or policy is None:
            raise RuntimeError("the benchmark requires a non-empty CPU KV tier")
        adaptive_choose = policy.choose
        if args.mode == "forced_restore":
            def force_restore(snapshot):
                decision = adaptive_choose(snapshot)
                if snapshot.join_admissible or not snapshot.restore_admissible:
                    return decision
                restore_us, recompute_us = policy.estimate(snapshot)
                return MaterializationDecision(
                    MaterializationKind.RESTORE,
                    MaterializationReason.RESTORE_FASTER,
                    restore_us,
                    recompute_us,
                )

            policy.choose = force_restore

        original_call = llm.model_runner.call

        def instrumented_call(method_name, *call_args):
            nonlocal active
            result = original_call(method_name, *call_args)
            if active is None:
                return result
            phase = active["phase"]
            if method_name == "run_batch" and call_args[0].is_prefill:
                batch = call_args[0]
                active["query_tokens"][phase] += sum(
                    plan.query_token_count for plan in batch.sequences
                )
                active["prefill_calls"][phase] += 1
            elif method_name == "enqueue_kv_transfer" and result:
                action = call_args[0]
                kind = action.kind.value
                active["transfer_counts"][kind] += 1
                active["transfer_bytes"][kind] += (
                    pool.page_bytes * action.valid_tokens
                    // llm.config.kvcache_block_size
                )
            return result

        llm.model_runner.call = instrumented_call

        def add_request(prompt: list[int]) -> int:
            llm.add_request(prompt, sampling)
            return llm.scheduler.waiting[-1].seq_id

        def drive(sequence_id: int) -> list[int]:
            output = None
            while not llm.is_finished():
                finished, _ = llm.step()
                for finished_id, tokens in finished:
                    if finished_id == sequence_id:
                        output = list(tokens)
            if output is None:
                raise RuntimeError("request completed without a benchmark output")
            return output

        def offload_page() -> None:
            action = manager.prepare_pressure_offload()
            if action is None:
                raise RuntimeError(
                    "producer did not leave one offloadable GPU prefix page"
                )
            llm._run_kv_transfers((action,))
            torch.cuda.synchronize()

        def run_round(round_id: int) -> tuple[dict, list[list[int]]]:
            nonlocal active
            manager.clear_prefix_cache()
            prompt = make_prompts(
                "same_wave_shared", 1, args.prompt_tokens, round_id
            )[0]
            active = _empty_stats()

            torch.cuda.synchronize()
            lifecycle_started = perf_counter()
            active["phase"] = "producer"
            producer_id = add_request(prompt)
            producer_output = drive(producer_id)

            active["phase"] = "setup"
            offload_page()
            if active["transfer_counts"]["d2h"] != 1:
                raise RuntimeError("setup must complete exactly one D2H transfer")

            torch.cuda.synchronize()
            follower_started = perf_counter()
            active["phase"] = "follower"
            follower_id = add_request(prompt)
            follower = llm.scheduler.waiting[-1]
            if follower.seq_id != follower_id:
                raise RuntimeError("follower admission changed unexpectedly")
            if not manager.sequence_needs_restore(follower):
                raise RuntimeError(
                    "D2H setup did not leave a CPU-only prefix for the follower"
                )
            if args.mode == "forced_recompute":
                manager.choose_sequence_recompute(follower)
            decisions_before = manager.tier_snapshot()["decisions"]

            follower_output = drive(follower_id)
            torch.cuda.synchronize()
            completed = perf_counter()

            follower_ttft_ms = (completed - follower_started) * 1000
            lifecycle_ms = (completed - lifecycle_started) * 1000
            elapsed_ms = (
                follower_ttft_ms
                if args.scenario == "restore_only"
                else lifecycle_ms
            )
            stats = active
            active = None
            expected_h2d = {
                "forced_restore": 1,
                "forced_recompute": 0,
            }.get(args.mode)
            if (
                expected_h2d is not None
                and stats["transfer_counts"]["h2d"] != expected_h2d
            ):
                raise RuntimeError(
                    f"{args.mode} performed an unexpected number of H2D transfers"
                )
            if (
                stats["transfer_counts"]["h2d"]
                and stats["transfer_bytes"]["h2d"]
                != stats["transfer_bytes"]["d2h"]
            ):
                raise RuntimeError("restore did not copy the D2H page extent back")
            decisions_after = manager.tier_snapshot()["decisions"]
            sample = {
                "elapsed_ms": elapsed_ms,
                "follower_ttft_ms": follower_ttft_ms,
                "lifecycle_ms": lifecycle_ms,
                "timed_query_tokens": (
                    stats["query_tokens"]["follower"]
                    if args.scenario == "restore_only"
                    else sum(stats["query_tokens"].values())
                ),
                "producer_query_tokens": stats["query_tokens"]["producer"],
                "follower_query_tokens": stats["query_tokens"]["follower"],
                "producer_prefill_calls": stats["prefill_calls"]["producer"],
                "follower_prefill_calls": stats["prefill_calls"]["follower"],
                "d2h_count": stats["transfer_counts"]["d2h"],
                "h2d_count": stats["transfer_counts"]["h2d"],
                "d2h_bytes": stats["transfer_bytes"]["d2h"],
                "h2d_bytes": stats["transfer_bytes"]["h2d"],
                "decisions": {
                    key: decisions_after[key] - decisions_before[key]
                    for key in decisions_after
                },
            }
            return sample, [producer_output, follower_output]

        for warmup_id in range(args.warmups):
            run_round(10_000 + warmup_id)

        samples, outputs = [], []
        for round_id in range(args.repeats):
            sample, result = run_round(round_id)
            samples.append(sample)
            outputs.append(result)

        elapsed = [sample["elapsed_ms"] for sample in samples]
        ttft = [sample["follower_ttft_ms"] for sample in samples]
        print(json.dumps({
            "mode": args.mode,
            "scenario": args.scenario,
            "samples": samples,
            "median_ms": statistics.median(elapsed),
            "p95_ms": percentile(elapsed, 0.95),
            "median_follower_ttft_ms": statistics.median(ttft),
            "output_sha256": json_digest(outputs),
            "tier": {
                "requested_bytes": int(args.cpu_kv_cache_mib * 2**20),
                "capacity_bytes": pool.capacity_bytes,
                "page_bytes": pool.page_bytes,
                "slots": pool.num_slots,
            },
            "environment": {
                "model": str(Path(args.model).resolve()),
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
    scenario: str,
) -> dict:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--child",
        "--model", args.model,
        "--mode", mode,
        "--scenario", scenario,
        "--prompt-tokens", str(args.prompt_tokens),
        "--repeats", str(args.repeats),
        "--warmups", str(args.warmups),
        "--cpu-kv-cache-mib", str(args.cpu_kv_cache_mib),
        "--max-inflight-transfers", str(args.max_inflight_transfers),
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


def _sample_values(results: list[dict], name: str) -> list:
    return [sample[name] for result in results for sample in result["samples"]]


def parent(args: argparse.Namespace) -> None:
    scenarios = tuple(args.scenario or SCENARIOS)
    report = {
        "method": {
            "process_order": list(PROCESS_ORDER),
            "process_isolation": "fresh engine per ABBA process",
            "timing": "CUDA-synchronized wall clock; model load excluded",
            "repeats_per_process": args.repeats,
            "warmups_per_process": args.warmups,
            "prompt_tokens": args.prompt_tokens,
            "cpu_kv_cache_mib": args.cpu_kv_cache_mib,
            "max_inflight_transfers": args.max_inflight_transfers,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "eager": args.eager,
        },
        "scenarios": {},
    }
    for scenario in scenarios:
        results = {
            mode: []
            for mode in ("adaptive", "forced_restore", "forced_recompute")
        }
        for mode in PROCESS_ORDER:
            results[mode].append(run_child(args, mode, scenario))
        if "environment" not in report:
            first = results["adaptive"][0]
            report["environment"] = first["environment"]
            report["tier"] = first["tier"]

        summary = {}
        for mode, process_results in results.items():
            elapsed = _sample_values(process_results, "elapsed_ms")
            ttft = _sample_values(process_results, "follower_ttft_ms")
            summary[mode] = {
                "median_ms": statistics.median(elapsed),
                "p25_ms": percentile(elapsed, 0.25),
                "p75_ms": percentile(elapsed, 0.75),
                "p95_ms": percentile(elapsed, 0.95),
                "median_follower_ttft_ms": statistics.median(ttft),
                "samples_ms": elapsed,
                "timed_query_tokens": sorted(set(
                    _sample_values(process_results, "timed_query_tokens")
                )),
                "producer_query_tokens": sorted(set(
                    _sample_values(process_results, "producer_query_tokens")
                )),
                "follower_query_tokens": sorted(set(
                    _sample_values(process_results, "follower_query_tokens")
                )),
                "d2h_count": sorted(set(
                    _sample_values(process_results, "d2h_count")
                )),
                "h2d_count": sorted(set(
                    _sample_values(process_results, "h2d_count")
                )),
                "d2h_bytes": sorted(set(
                    _sample_values(process_results, "d2h_bytes")
                )),
                "h2d_bytes": sorted(set(
                    _sample_values(process_results, "h2d_bytes")
                )),
                "decisions": {
                    key: sum(
                        sample["decisions"][key]
                        for result in process_results
                        for sample in result["samples"]
                    )
                    for key in process_results[0]["samples"][0]["decisions"]
                },
                "output_sha256": sorted({
                    result["output_sha256"] for result in process_results
                }),
            }
        summary["forced_restore_speedup"] = (
            summary["forced_recompute"]["median_ms"]
            / summary["forced_restore"]["median_ms"]
        )
        summary["adaptive_speedup"] = (
            summary["forced_recompute"]["median_ms"]
            / summary["adaptive"]["median_ms"]
        )
        summary["outputs_match"] = len({
            digest
            for mode in results
            for digest in summary[mode]["output_sha256"]
        }) == 1
        report["scenarios"][scenario] = summary
        print(json.dumps({
            "completed": scenario,
            "adaptive_ms": summary["adaptive"]["median_ms"],
            "forced_restore_ms": summary["forced_restore"]["median_ms"],
            "forced_recompute_ms": summary["forced_recompute"]["median_ms"],
            "forced_restore_speedup": summary["forced_restore_speedup"],
            "adaptive_speedup": summary["adaptive_speedup"],
            "outputs_match": summary["outputs_match"],
        }, sort_keys=True), flush=True)
        if not summary["outputs_match"] or any(
            len(summary[mode]["output_sha256"]) != 1
            for mode in results
        ):
            raise RuntimeError(
                f"{scenario} materialization outputs differ"
            )
    payload = json.dumps(report, separators=(",", ":"), sort_keys=True) + "\n"
    if args.output_json:
        output = Path(args.output_json)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload)
    print("FINAL_JSON " + json.dumps(report, sort_keys=True))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fair GPU/pinned-CPU KV restore versus recompute benchmark."
    )
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--mode", choices=("adaptive", "forced_restore", "forced_recompute")
    )
    parser.add_argument(
        "--scenario",
        action="append",
        choices=SCENARIOS,
        help="workload to run; repeatable (default: both)",
    )
    parser.add_argument("--prompt-tokens", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--cpu-kv-cache-mib", type=float, default=64.0)
    parser.add_argument("--max-inflight-transfers", type=int, default=2)
    parser.add_argument("--coalescing-min-tokens", type=int, default=256)
    parser.add_argument("--min-saved-tokens", type=int, default=1024)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--output-json")
    args = parser.parse_args()
    if not Path(args.model).is_dir():
        parser.error(f"model snapshot is not a directory: {args.model}")
    if args.prompt_tokens < 2:
        parser.error("--prompt-tokens must be at least 2")
    if args.repeats <= 0 or args.warmups < 0:
        parser.error("repeats must be positive and warmups non-negative")
    if args.cpu_kv_cache_mib <= 0 or args.max_inflight_transfers <= 0:
        parser.error("CPU tier size and transfer count must be positive")
    if args.child:
        if args.mode is None or not args.scenario or len(args.scenario) != 1:
            parser.error("child mode requires one mode and one scenario")
        args.scenario = args.scenario[0]
    elif args.mode is not None:
        parser.error("--mode is reserved for child processes")
    return args


if __name__ == "__main__":
    parsed = parse_args()
    if parsed.child:
        child(parsed)
    else:
        parent(parsed)
