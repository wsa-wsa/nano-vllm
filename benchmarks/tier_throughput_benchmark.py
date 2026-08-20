#!/usr/bin/env python3
"""Throughput comparison for adaptive, forced-restore, and recompute routes.

Every timed follower wave starts from an identical CPU-only Prefix fixture.
Producer Prefill and D2H setup are excluded from request latency, but their
transfer counts, bytes, and synchronized wall time remain in the raw record.
Coalescing is disabled so H2D single-flight is measured independently.
"""

from __future__ import annotations

import argparse
import atexit
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import statistics
import subprocess
import sys
from time import perf_counter

from benchmark_common import child_environment, install_dynamic_distributed_port, json_digest, percentile
from cache_throughput_benchmark import _summarize


DEFAULT_MODEL = str(
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots"
    / "c1899de289a04d12100db370d81485cdf75e47ca"
)
MODES = ("adaptive", "forced_restore", "forced_recompute")
PROCESS_ORDER = (
    "adaptive", "forced_restore", "forced_recompute",
    "forced_restore", "forced_recompute", "adaptive",
    "forced_recompute", "adaptive", "forced_restore",
)


@dataclass(frozen=True, slots=True)
class TierWorkload:
    name: str
    prefix_tokens: int
    fanout: int
    output_tokens: int
    suffix_tokens: int = 1

    @property
    def key(self) -> str:
        key = (
            f"{self.name}:prefix={self.prefix_tokens}:fanout={self.fanout}:"
            f"output={self.output_tokens}"
        )
        return key if self.suffix_tokens == 1 else f"{key}:suffix={self.suffix_tokens}"

    @classmethod
    def parse(cls, value: str) -> "TierWorkload":
        parts = value.split(":")
        if len(parts) not in (4, 5):
            raise ValueError(
                "workload must be name:prefix:fanout:output[:suffix]"
            )
        return cls(parts[0], *(int(item) for item in parts[1:]))

    def encode(self) -> str:
        return (
            f"{self.name}:{self.prefix_tokens}:{self.fanout}:"
            f"{self.output_tokens}:{self.suffix_tokens}"
        )


CORE_WORKLOADS = (
    TierWorkload("tier256", 256, 8, 1),
    TierWorkload("tier1k", 1024, 8, 1),
    TierWorkload("tier4k", 4096, 4, 1),
    TierWorkload("tier1k_fanout2", 1024, 2, 1),
    TierWorkload("tier1k_long_output", 1024, 8, 128),
)


def _tokens(workload: TierWorkload, _round_id: int) -> tuple[list[int], list[list[int]]]:
    salt = {256: 20_811, 1024: 20_810, 4096: 20_813}.get(
        workload.prefix_tokens,
        30_000 + workload.prefix_tokens,
    )
    body = [872, 198, 9707, 0] * ((workload.prefix_tokens + 3) // 4)
    prefix = [salt] + body[:workload.prefix_tokens - 1]
    followers = [
        prefix + [100 + (index + offset) % 8 for offset in range(workload.suffix_tokens)]
        for index in range(workload.fanout)
    ]
    return prefix, followers


def _counter_delta(after: dict, before: dict) -> dict:
    return {key: after[key] - before[key] for key in after}


def child(args: argparse.Namespace, workloads: tuple[TierWorkload, ...]) -> None:
    import torch

    from nanovllm import LLM, SamplingParams
    from nanovllm.engine.kv_materialization import (
        KVMaterializationPolicy,
        MaterializationDecision,
        MaterializationKind,
        MaterializationReason,
    )
    from nanovllm.engine.kv_transfer import KVTransferKind

    install_dynamic_distributed_port()

    class Greedy:
        def __call__(self, logits, _temperatures):
            return logits.argmax(dim=-1)

    llm = None
    active: dict | None = None
    try:
        maximum_tokens = max(
            item.prefix_tokens + item.suffix_tokens + item.output_tokens
            for item in workloads
        )
        maximum_fanout = max(item.fanout for item in workloads)
        maximum_budget = max(
            item.fanout * (item.prefix_tokens + item.suffix_tokens)
            for item in workloads
        )
        llm = LLM(
            args.model,
            enforce_eager=args.eager,
            tensor_parallel_size=1,
            enable_prefix_cache=True,
            prefix_coalescing_min_tokens=0,
            prefix_coalescing_min_saved_tokens=0,
            max_model_len=maximum_tokens + 8,
            max_num_batched_tokens=max(1200, maximum_budget + 32),
            max_num_prefill_tokens=max(1200, maximum_budget + 32),
            max_num_seqs=maximum_fanout + 2,
            gpu_memory_utilization=args.gpu_memory_utilization,
            cpu_kv_cache_bytes=int(args.cpu_kv_cache_mib * 2**20),
            cpu_kv_cache_max_inflight_transfers=args.max_inflight_transfers,
        )
        llm.model_runner.sampler = Greedy()
        manager = llm.scheduler.block_manager
        pool = manager.pinned_kv_pool
        if pool is None:
            raise RuntimeError("tier benchmark requires a pinned CPU pool")

        original_call = llm.model_runner.call

        def instrumented_call(method_name, *call_args):
            nonlocal active
            result = original_call(method_name, *call_args)
            if active is not None and method_name == "run_batch":
                batch = call_args[0]
                if batch.is_prefill:
                    active["query_tokens"][active["phase"]] += sum(
                        plan.query_token_count for plan in batch.sequences
                    )
            return result

        llm.model_runner.call = instrumented_call
        original_transfers = llm._run_kv_transfers

        def timed_transfers(actions):
            nonlocal active
            torch.cuda.synchronize()
            started = perf_counter()
            result = original_transfers(actions)
            torch.cuda.synchronize()
            duration_ms = (perf_counter() - started) * 1000
            if active is not None:
                phase = active["phase"]
                for action in actions:
                    direction = action.kind.value
                    byte_count = (
                        pool.page_bytes * action.valid_tokens
                        + llm.config.kvcache_block_size - 1
                    ) // llm.config.kvcache_block_size
                    active["transfer_counts"][phase][direction] += 1
                    active["transfer_bytes"][phase][direction] += byte_count
                    active["transfer_duration_ms"][phase][direction] += (
                        duration_ms / len(actions)
                    )
            return result

        llm._run_kv_transfers = timed_transfers

        def configure_policy() -> None:
            policy = KVMaterializationPolicy()
            if args.mode == "forced_restore":
                adaptive_choose = policy.choose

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
            elif args.mode == "forced_recompute":
                adaptive_choose = policy.choose

                def force_recompute(snapshot):
                    decision = adaptive_choose(snapshot)
                    if snapshot.join_admissible or not snapshot.restore_admissible:
                        return decision
                    restore_us, recompute_us = policy.estimate(snapshot)
                    return MaterializationDecision(
                        MaterializationKind.RECOMPUTE,
                        MaterializationReason.RECOMPUTE_FASTER,
                        restore_us,
                        recompute_us,
                    )

                policy.choose = force_recompute
            choose = policy.choose

            def record_choice(snapshot):
                decision = choose(snapshot)
                if active is not None and active["phase"] == "follower":
                    active["materialization_estimates"].append({
                        "snapshot": asdict(snapshot),
                        "kind": decision.kind.value,
                        "reason": decision.reason.value,
                        "restore_us": decision.restore_us,
                        "recompute_us": decision.recompute_us,
                    })
                return decision

            policy.choose = record_choice
            llm.scheduler.materialization_policy = policy

        def add(prompt: list[int], sampling) -> object:
            llm.add_request(prompt, sampling)
            return llm.scheduler.waiting[-1]

        def drive_setup(sequence) -> list[int]:
            output = None
            while not llm.is_finished():
                finished, _ = llm.step()
                for sequence_id, tokens in finished:
                    if sequence_id == sequence.seq_id:
                        output = list(tokens)
            if output is None:
                raise RuntimeError("setup producer did not finish")
            return output

        def offload_prefix(expected_pages: int) -> None:
            for _ in range(expected_pages):
                action = manager.prepare_pressure_offload()
                if action is None:
                    raise RuntimeError("not enough offloadable Prefix pages")
                if action.kind is not KVTransferKind.D2H:
                    raise RuntimeError("pressure offload returned a non-D2H action")
                llm._run_kv_transfers((action,))
            if manager.prepare_pressure_offload() is not None:
                raise RuntimeError("producer exposed more Prefix pages than expected")

        def run_round(workload: TierWorkload, round_id: int) -> dict:
            nonlocal active
            manager.clear_prefix_cache()
            prefix, prompts = _tokens(workload, round_id)
            active = {
                "phase": "setup",
                "query_tokens": {"setup": 0, "follower": 0},
                "transfer_counts": {
                    phase: {"d2h": 0, "h2d": 0}
                    for phase in ("setup", "follower")
                },
                "transfer_bytes": {
                    phase: {"d2h": 0, "h2d": 0}
                    for phase in ("setup", "follower")
                },
                "transfer_duration_ms": {
                    phase: {"d2h": 0.0, "h2d": 0.0}
                    for phase in ("setup", "follower")
                },
                "materialization_estimates": [],
            }
            setup_sampling = SamplingParams(
                temperature=1.0, max_tokens=1, ignore_eos=True
            )
            producer = add(prefix, setup_sampling)
            producer_output = drive_setup(producer)
            expected_pages = (
                workload.prefix_tokens + llm.config.kvcache_block_size - 1
            ) // llm.config.kvcache_block_size
            offload_prefix(expected_pages)
            if active["transfer_counts"]["setup"]["d2h"] != expected_pages:
                raise RuntimeError("D2H setup page count is inconsistent")

            sampling = SamplingParams(
                temperature=1.0,
                max_tokens=workload.output_tokens,
                ignore_eos=True,
            )
            sequences = [add(prompt, sampling) for prompt in prompts]
            cpu_candidates = sum(manager.sequence_needs_restore(seq) for seq in sequences)
            if cpu_candidates != len(sequences):
                raise RuntimeError("timed requests did not start from CPU-only Prefix hits")
            before = manager.tier_snapshot()
            torch.cuda.synchronize()
            baseline_memory = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            started = perf_counter()
            arrivals = {sequence.seq_id: started for sequence in sequences}
            first_tokens: dict[int, float] = {}
            completions: dict[int, float] = {}
            outputs: dict[int, list[int]] = {}
            active["phase"] = "follower"
            while not llm.is_finished():
                finished, _ = llm.step()
                torch.cuda.synchronize()
                observed = perf_counter()
                for sequence in sequences:
                    if (
                        sequence.seq_id not in first_tokens
                        and sequence.num_completion_tokens > 0
                    ):
                        first_tokens[sequence.seq_id] = observed
                for sequence_id, tokens in finished:
                    completions[sequence_id] = observed
                    outputs[sequence_id] = list(tokens)
            torch.cuda.synchronize()
            after = manager.tier_snapshot()
            window = max(completions.values()) - started
            request_rows = []
            ordered_outputs = []
            for sequence in sequences:
                sequence_id = sequence.seq_id
                first, end = first_tokens[sequence_id], completions[sequence_id]
                tokens = outputs[sequence_id]
                ordered_outputs.append(tokens)
                request_rows.append({
                    "ttft_ms": (first - arrivals[sequence_id]) * 1000,
                    "e2e_latency_ms": (end - arrivals[sequence_id]) * 1000,
                    "tpot_ms": (
                        (end - first) * 1000 / (len(tokens) - 1)
                        if len(tokens) > 1
                        else None
                    ),
                    "output_tokens": len(tokens),
                })
            query_tokens = active["query_tokens"]["follower"]
            logical_prompt_tokens = sum(map(len, prompts))
            peak_memory = torch.cuda.max_memory_allocated()
            sample = {
                "round_id": round_id,
                "request_throughput_req_s": len(prompts) / window,
                "output_throughput_tok_s": sum(map(len, ordered_outputs)) / window,
                "prefill_query_tokens": query_tokens,
                "logical_prompt_tokens": logical_prompt_tokens,
                "effective_prefill_token_hit_rate": max(
                    0.0, 1.0 - query_tokens / logical_prompt_tokens
                ),
                "initial_cpu_candidate_rate": cpu_candidates / len(sequences),
                "initial_gpu_candidate_rate": 0.0,
                "gpu_peak_allocated_bytes": peak_memory,
                "gpu_peak_delta_bytes": max(0, peak_memory - baseline_memory),
                "requests": request_rows,
                "output_token_ids": ordered_outputs,
                "output_sha256": json_digest(ordered_outputs),
                "producer_output_sha256": json_digest(producer_output),
                "expected_prefix_pages": expected_pages,
                "d2h_setup_ops": active["transfer_counts"]["setup"]["d2h"],
                "d2h_setup_bytes": active["transfer_bytes"]["setup"]["d2h"],
                "d2h_setup_ms": active["transfer_duration_ms"]["setup"]["d2h"],
                "h2d_ops": active["transfer_counts"]["follower"]["h2d"],
                "h2d_bytes": active["transfer_bytes"]["follower"]["h2d"],
                "h2d_duration_ms": active["transfer_duration_ms"]["follower"]["h2d"],
                "h2d_ops_per_prefix_page": (
                    active["transfer_counts"]["follower"]["h2d"] / expected_pages
                ),
                "decisions": _counter_delta(after["decisions"], before["decisions"]),
                "decision_reasons": _counter_delta(
                    after["decision_reasons"], before["decision_reasons"]
                ),
                "materialization_estimates": active[
                    "materialization_estimates"
                ],
            }
            active = None
            return sample

        results = {}
        for workload_index, workload in enumerate(workloads):
            configure_policy()
            for warmup_id in range(args.warmups):
                run_round(workload, 30_000 + workload_index * 100 + warmup_id)
            samples = [
                run_round(workload, workload_index * 1_000 + repeat)
                for repeat in range(args.repeats)
            ]
            results[workload.key] = {
                "workload": asdict(workload),
                "samples": samples,
            }
            print(json.dumps({
                "completed": workload.key,
                "mode": args.mode,
                "median_req_s": statistics.median(
                    sample["request_throughput_req_s"] for sample in samples
                ),
                "h2d_ops": sorted({sample["h2d_ops"] for sample in samples}),
            }, sort_keys=True), flush=True)

        print("CHILD_JSON " + json.dumps({
            "mode": args.mode,
            "environment": {
                "gpu": torch.cuda.get_device_name(0),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "eager": args.eager,
                "gpu_memory_utilization": args.gpu_memory_utilization,
                "num_kvcache_blocks": len(manager.blocks),
                "cpu_capacity_pages": pool.num_slots,
                "cpu_page_bytes": pool.page_bytes,
            },
            "results": results,
        }, sort_keys=True))
    finally:
        if llm is not None:
            atexit.unregister(llm.exit)
            llm.exit()


def run_child(args: argparse.Namespace, mode: str, workloads: tuple[TierWorkload, ...]) -> dict:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--child",
        "--model", args.model,
        "--mode", mode,
        "--source-root", args.current_root,
        "--repeats", str(args.repeats),
        "--warmups", str(args.warmups),
        "--cpu-kv-cache-mib", str(args.cpu_kv_cache_mib),
        "--max-inflight-transfers", str(args.max_inflight_transfers),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
    ]
    for workload in workloads:
        command.extend(("--workload", workload.encode()))
    if args.eager:
        command.append("--eager")
    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        cwd=args.current_root,
        env=child_environment(args.current_root),
    )
    records = [line for line in completed.stdout.splitlines() if line.startswith("CHILD_JSON ")]
    if len(records) != 1:
        raise RuntimeError(
            f"{mode} child emitted {len(records)} JSON records\n{completed.stdout}\n{completed.stderr}"
        )
    return json.loads(records[0].removeprefix("CHILD_JSON "))


def _tier_summary(samples: list[dict]) -> dict:
    summary = _summarize(samples)

    def distribution(name: str) -> dict:
        values = [float(sample[name]) for sample in samples]
        return {
            "p50": statistics.median(values),
            "p95": percentile(values, 0.95),
            "samples": values,
        }

    summary["tier"] = {
        name: distribution(name)
        for name in (
            "initial_cpu_candidate_rate",
            "initial_gpu_candidate_rate",
            "d2h_setup_ops",
            "d2h_setup_bytes",
            "d2h_setup_ms",
            "h2d_ops",
            "h2d_bytes",
            "h2d_duration_ms",
            "h2d_ops_per_prefix_page",
        )
    }
    summary["tier"]["decisions"] = {
        key: sum(sample["decisions"][key] for sample in samples)
        for key in samples[0]["decisions"]
    }
    summary["tier"]["decision_reasons"] = {
        key: sum(sample["decision_reasons"][key] for sample in samples)
        for key in samples[0]["decision_reasons"]
    }
    return summary


def parent(args: argparse.Namespace, workloads: tuple[TierWorkload, ...]) -> None:
    mode_results = {
        mode: {workload.key: [] for workload in workloads} for mode in MODES
    }
    total_processes = len(workloads) * len(PROCESS_ORDER)
    process_index = 0
    for workload in workloads:
        for mode in PROCESS_ORDER:
            process_index += 1
            print(
                f"[{process_index}/{total_processes}] running {workload.name} {mode}",
                flush=True,
            )
            mode_results[mode][workload.key].append(
                run_child(args, mode, (workload,))
            )

    report = {
        "schema_version": 1,
        "method": {
            "process_order": list(PROCESS_ORDER),
            "process_isolation": (
                "fresh process and engine for every workload/mode item in a "
                "position-balanced rotation"
            ),
            "warmups_per_process": args.warmups,
            "repeats_per_process": args.repeats,
            "timing": "CUDA synchronized after every step and transfer; producer plus D2H setup excluded",
            "coalescing": "disabled to isolate CPU-tier H2D single-flight",
            "commit": args.current_commit,
        },
        "environment": mode_results["adaptive"][workloads[0].key][0]["environment"],
        "workloads": {},
    }
    for workload in workloads:
        summary = {}
        digest_sets = []
        for mode in MODES:
            samples = [
                sample
                for result in mode_results[mode][workload.key]
                for sample in result["results"][workload.key]["samples"]
            ]
            summary[mode] = _tier_summary(samples)
            digest_sets.append(tuple(summary[mode]["output_sha256"]))
        summary["outputs_match"] = len(set(digest_sets)) == 1
        adaptive_req_s = summary["adaptive"]["request_throughput_req_s"]["p50"]
        restore_req_s = summary["forced_restore"]["request_throughput_req_s"]["p50"]
        recompute_req_s = summary["forced_recompute"]["request_throughput_req_s"]["p50"]
        summary["adaptive_vs_best_fixed_req_s"] = adaptive_req_s / max(
            restore_req_s, recompute_req_s
        )
        report["workloads"][workload.key] = summary
        print(json.dumps({
            "completed": workload.key,
            "adaptive_req_s": adaptive_req_s,
            "forced_restore_req_s": restore_req_s,
            "forced_recompute_req_s": recompute_req_s,
            "adaptive_vs_best_fixed": summary["adaptive_vs_best_fixed_req_s"],
            "outputs_match": summary["outputs_match"],
        }, sort_keys=True), flush=True)
    report["all_outputs_match"] = all(
        item["outputs_match"] for item in report["workloads"].values()
    )

    payload = json.dumps(report, separators=(",", ":"), sort_keys=True) + "\n"
    if args.output_json:
        output = Path(args.output_json)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload)
    print("FINAL_JSON " + json.dumps(report, sort_keys=True))


def parse_args() -> tuple[argparse.Namespace, tuple[TierWorkload, ...]]:
    parser = argparse.ArgumentParser(description="Tiered KV request-throughput benchmark.")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--source-root", help=argparse.SUPPRESS)
    parser.add_argument(
        "--current-root",
        default=str(Path(__file__).resolve().parents[1]),
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--cpu-kv-cache-mib", type=float, default=512.0)
    parser.add_argument("--max-inflight-transfers", type=int, default=2)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--current-commit", default="HEAD")
    parser.add_argument("--output-json")
    parser.add_argument(
        "--workload",
        action="append",
        help="name:prefix:fanout:output[:suffix] (suffix defaults to 1)",
    )
    args = parser.parse_args()
    workloads = tuple(TierWorkload.parse(item) for item in args.workload) if args.workload else CORE_WORKLOADS
    if not Path(args.model).is_dir():
        parser.error(f"model snapshot is not a directory: {args.model}")
    if args.repeats < 1 or args.warmups < 0:
        parser.error("repeats must be positive and warmups non-negative")
    if args.cpu_kv_cache_mib <= 0 or args.max_inflight_transfers <= 0:
        parser.error("CPU tier capacity and transfer limit must be positive")
    if any(
        item.prefix_tokens < 1
        or item.fanout < 1
        or item.output_tokens < 1
        or item.suffix_tokens < 0
        for item in workloads
    ):
        parser.error("invalid workload")
    if args.child and (args.mode is None or args.source_root is None):
        parser.error("child mode requires --mode and --source-root")
    if not args.child and args.mode is not None:
        parser.error("--mode is reserved for child processes")
    return args, workloads


if __name__ == "__main__":
    parsed, selected_workloads = parse_args()
    if parsed.child:
        child(parsed, selected_workloads)
    else:
        parent(parsed, selected_workloads)
