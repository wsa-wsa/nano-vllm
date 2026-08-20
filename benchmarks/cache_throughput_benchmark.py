#!/usr/bin/env python3
"""Process-isolated Prefix cache throughput and attribution benchmark.

The parent compares the upstream whole-block hash cache, the current Prefix
Tree with in-flight coalescing disabled, and the complete Prefix runtime.  A
fresh process is used for every workload/mode item in the symmetric process
order. Each child loads the model once, warms its workload with disjoint token
IDs, and emits all request-level samples as JSON.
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
from time import perf_counter, sleep

from benchmark_common import (
    child_environment,
    install_dynamic_distributed_port,
    json_digest,
    percentile,
)


DEFAULT_MODEL = str(
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots"
    / "c1899de289a04d12100db370d81485cdf75e47ca"
)
MODES = ("upstream", "tree_only", "full")
PROCESS_ORDER = (
    "upstream", "tree_only", "full",
    "tree_only", "full", "upstream",
    "full", "upstream", "tree_only",
)


@dataclass(frozen=True, slots=True)
class Workload:
    name: str
    pattern: str
    prefix_tokens: int
    fanout: int
    arrival_ms: int
    output_tokens: int

    @property
    def prompt_tokens(self) -> int:
        return self.prefix_tokens + 1

    @property
    def key(self) -> str:
        return (
            f"{self.name}:pattern={self.pattern}:prefix={self.prefix_tokens}:"
            f"fanout={self.fanout}:arrival={self.arrival_ms}ms:"
            f"output={self.output_tokens}"
        )

    @classmethod
    def parse(cls, value: str) -> "Workload":
        parts = value.split(":")
        if len(parts) != 6:
            raise ValueError(
                "workload must be name:pattern:prefix:fanout:arrival_ms:output"
            )
        return cls(parts[0], parts[1], *(int(item) for item in parts[2:]))

    def encode(self) -> str:
        return ":".join((
            self.name,
            self.pattern,
            str(self.prefix_tokens),
            str(self.fanout),
            str(self.arrival_ms),
            str(self.output_tokens),
        ))


CORE_WORKLOADS = (
    Workload("prefix256", "same_wave", 256, 8, 0, 1),
    Workload("prefix1k", "same_wave", 1024, 8, 0, 1),
    Workload("prefix4k", "same_wave", 4096, 4, 0, 1),
    Workload("fanout2", "same_wave", 1024, 2, 0, 1),
    Workload("fanout4", "same_wave", 1024, 4, 0, 1),
    Workload("fanout16", "same_wave", 1024, 16, 0, 1),
    Workload("arrival10", "same_wave", 1024, 8, 10, 1),
    Workload("arrival50", "same_wave", 1024, 8, 50, 1),
    Workload("long_output", "same_wave", 1024, 8, 0, 128),
    Workload("no_share", "no_share", 1024, 8, 0, 1),
    Workload("completed", "completed", 1024, 8, 0, 1),
    Workload("partial_cow", "completed", 200, 4, 0, 1),
)


def _prompts(workload: Workload, _round_id: int) -> tuple[list[int] | None, list[list[int]]]:
    salt = {256: 20_811, 1024: 20_810, 4096: 20_813}.get(
        workload.prefix_tokens,
        20_000 + workload.prefix_tokens,
    )
    body = [872, 198, 9707, 0] * ((workload.prefix_tokens + 3) // 4)
    common = [salt] + body[:workload.prefix_tokens - 1]
    stable_tail_count = 2 if workload.name == "fanout4" else 8
    tails = [100 + index % stable_tail_count for index in range(workload.fanout)]
    if workload.pattern == "no_share":
        prompts = [
            [salt + 1_000 * (index + 1)]
            + body[:workload.prefix_tokens - 1]
            + [tails[index]]
            for index in range(workload.fanout)
        ]
        producer = None
    elif workload.pattern == "same_wave":
        prompts = [common + [tail] for tail in tails]
        producer = None
    elif workload.pattern == "completed":
        producer = common
        prompts = [common + [tail] for tail in tails]
    else:
        raise ValueError(f"unknown workload pattern: {workload.pattern}")
    if any(len(prompt) != workload.prompt_tokens for prompt in prompts):
        raise AssertionError("benchmark generated a malformed prompt")
    return producer, prompts


def _summarize(samples: list[dict]) -> dict:
    requests = [item for sample in samples for item in sample["requests"]]

    def values(name: str, rows: list[dict] = requests) -> list[float]:
        return [float(item[name]) for item in rows if item[name] is not None]

    def distribution(name: str, rows: list[dict] = requests) -> dict:
        data = values(name, rows)
        if not data:
            return {"p50": None, "p95": None, "samples": []}
        return {
            "p50": statistics.median(data),
            "p95": percentile(data, 0.95),
            "samples": data,
        }

    logical = sum(sample["logical_prompt_tokens"] for sample in samples)
    query = sum(sample["prefill_query_tokens"] for sample in samples)
    return {
        "request_throughput_req_s": distribution(
            "request_throughput_req_s", samples
        ),
        "output_throughput_tok_s": distribution(
            "output_throughput_tok_s", samples
        ),
        "ttft_ms": distribution("ttft_ms"),
        "e2e_latency_ms": distribution("e2e_latency_ms"),
        "tpot_ms": distribution("tpot_ms"),
        "prefill_query_tokens": {
            "median_per_round": statistics.median(values("prefill_query_tokens", samples)),
            "samples": [sample["prefill_query_tokens"] for sample in samples],
        },
        "effective_prefill_token_hit_rate": (
            max(0.0, 1.0 - query / logical) if logical else 0.0
        ),
        "gpu_peak_allocated_bytes": {
            "median": statistics.median(values("gpu_peak_allocated_bytes", samples)),
            "max": max(values("gpu_peak_allocated_bytes", samples)),
        },
        "gpu_peak_delta_bytes": {
            "median": statistics.median(values("gpu_peak_delta_bytes", samples)),
            "max": max(values("gpu_peak_delta_bytes", samples)),
        },
        "output_sha256": sorted({sample["output_sha256"] for sample in samples}),
        "samples": samples,
    }


def child(args: argparse.Namespace, workloads: tuple[Workload, ...]) -> None:
    import torch

    from nanovllm import LLM, SamplingParams

    install_dynamic_distributed_port()

    class Greedy:
        def __call__(self, logits, _temperatures):
            return logits.argmax(dim=-1)

    llm = None
    try:
        maximum_tokens = max(item.prompt_tokens + item.output_tokens for item in workloads)
        maximum_fanout = max(item.fanout for item in workloads)
        maximum_budget = max(item.fanout * item.prompt_tokens for item in workloads)
        prefix_enabled = args.mode != "upstream"
        coalescing_tokens = args.coalescing_min_tokens if args.mode == "full" else 0
        coalescing_saved_tokens = (
            args.coalescing_min_saved_tokens if args.mode == "full" else 0
        )
        llm = LLM(
            args.model,
            enforce_eager=args.eager,
            tensor_parallel_size=1,
            enable_prefix_cache=prefix_enabled,
            prefix_coalescing_min_tokens=coalescing_tokens,
            prefix_coalescing_min_saved_tokens=coalescing_saved_tokens,
            max_model_len=maximum_tokens + 8,
            max_num_batched_tokens=max(1200, maximum_budget + 32),
            max_num_prefill_tokens=max(1200, maximum_budget + 32),
            max_num_seqs=maximum_fanout + 2,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )
        llm.model_runner.sampler = Greedy()

        def clear_current_cache() -> None:
            manager = getattr(llm.scheduler, "block_manager", None)
            clear = getattr(manager, "clear_prefix_cache", None)
            if clear is not None:
                clear()
                return
            hash_index = getattr(manager, "hash_to_block_id", None)
            if hash_index is None:
                return
            if any(block.ref_count for block in manager.blocks):
                raise RuntimeError("cannot clear an active upstream Hash Cache")
            hash_index.clear()
            manager.used_block_ids.clear()
            manager.free_block_ids.clear()
            manager.free_block_ids.extend(range(len(manager.blocks)))
            for block in manager.blocks:
                block.hash = -1
                block.token_ids = []

        def add(prompt: list[int], sampling) -> object:
            llm.add_request(prompt, sampling)
            return llm.scheduler.waiting[-1]

        def finish_setup(prompt: list[int], round_id: int) -> None:
            setup_sampling = SamplingParams(
                temperature=1.0, max_tokens=1, ignore_eos=True
            )
            sequence = add(prompt, setup_sampling)
            while not llm.is_finished():
                llm.step()
            if sequence.num_completion_tokens != 1:
                raise RuntimeError(f"setup producer {round_id} did not finish")
            torch.cuda.synchronize()

        def run_round(workload: Workload, round_id: int) -> dict:
            clear_current_cache()
            producer, prompts = _prompts(workload, round_id)
            if producer is not None:
                finish_setup(producer, round_id)

            sampling = SamplingParams(
                temperature=1.0,
                max_tokens=workload.output_tokens,
                ignore_eos=True,
            )
            torch.cuda.synchronize()
            baseline_memory = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            started = perf_counter()
            next_request = 0
            sequences: dict[int, object] = {}
            request_order: list[int] = []
            arrivals: dict[int, float] = {}
            first_tokens: dict[int, float] = {}
            completions: dict[int, float] = {}
            outputs: dict[int, list[int]] = {}
            prefill_query_tokens = 0

            while next_request < len(prompts) or not llm.is_finished():
                now = perf_counter()
                due = started + next_request * workload.arrival_ms / 1000
                while next_request < len(prompts) and now >= due:
                    sequence = add(prompts[next_request], sampling)
                    sequence_id = sequence.seq_id
                    sequences[sequence_id] = sequence
                    request_order.append(sequence_id)
                    arrivals[sequence_id] = perf_counter()
                    next_request += 1
                    if next_request < len(prompts):
                        due = started + next_request * workload.arrival_ms / 1000
                    now = perf_counter()
                if not llm.is_finished():
                    finished, num_tokens = llm.step()
                    torch.cuda.synchronize()
                    observed = perf_counter()
                    if num_tokens > 0:
                        prefill_query_tokens += num_tokens
                    for sequence_id, sequence in sequences.items():
                        if (
                            sequence_id not in first_tokens
                            and sequence.num_completion_tokens > 0
                        ):
                            first_tokens[sequence_id] = observed
                    for sequence_id, tokens in finished:
                        completions[sequence_id] = observed
                        outputs[sequence_id] = list(tokens)
                elif next_request < len(prompts):
                    sleep(max(0.0, due - perf_counter()))

            torch.cuda.synchronize()
            ended = max(completions.values())
            window = ended - min(arrivals.values())
            request_rows = []
            for sequence_id in request_order:
                first = first_tokens[sequence_id]
                end = completions[sequence_id]
                output_count = len(outputs[sequence_id])
                request_rows.append({
                    "ttft_ms": (first - arrivals[sequence_id]) * 1000,
                    "e2e_latency_ms": (end - arrivals[sequence_id]) * 1000,
                    "tpot_ms": (
                        (end - first) * 1000 / (output_count - 1)
                        if output_count > 1
                        else None
                    ),
                    "output_tokens": output_count,
                })
            ordered_outputs = [outputs[item] for item in request_order]
            logical_prompt_tokens = sum(len(prompt) for prompt in prompts)
            peak_memory = torch.cuda.max_memory_allocated()
            return {
                "round_id": round_id,
                "request_throughput_req_s": len(prompts) / window,
                "output_throughput_tok_s": sum(map(len, ordered_outputs)) / window,
                "prefill_query_tokens": prefill_query_tokens,
                "logical_prompt_tokens": logical_prompt_tokens,
                "effective_prefill_token_hit_rate": max(
                    0.0, 1.0 - prefill_query_tokens / logical_prompt_tokens
                ),
                "gpu_peak_allocated_bytes": peak_memory,
                "gpu_peak_delta_bytes": max(0, peak_memory - baseline_memory),
                "requests": request_rows,
                "output_token_ids": ordered_outputs,
                "output_sha256": json_digest(ordered_outputs),
            }

        results = {}
        for workload_index, workload in enumerate(workloads):
            for warmup_id in range(args.warmups):
                run_round(workload, 20_000 + workload_index * 100 + warmup_id)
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
                    item["request_throughput_req_s"] for item in samples
                ),
            }, sort_keys=True), flush=True)

        print("CHILD_JSON " + json.dumps({
            "mode": args.mode,
            "source_root": str(Path(args.source_root).resolve()),
            "source_head": args.source_head,
            "environment": {
                "gpu": torch.cuda.get_device_name(0),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "eager": args.eager,
                "gpu_memory_utilization": args.gpu_memory_utilization,
                "num_kvcache_blocks": len(llm.scheduler.block_manager.blocks),
            },
            "results": results,
        }, sort_keys=True))
    finally:
        if llm is not None:
            atexit.unregister(llm.exit)
            llm.exit()


def run_child(
    args: argparse.Namespace,
    mode: str,
    workloads: tuple[Workload, ...],
) -> dict:
    source_root = args.upstream_root if mode == "upstream" else args.current_root
    source_head = args.upstream_commit if mode == "upstream" else args.current_commit
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--child",
        "--model", args.model,
        "--mode", mode,
        "--source-root", source_root,
        "--source-head", source_head,
        "--repeats", str(args.repeats),
        "--warmups", str(args.warmups),
        "--coalescing-min-tokens", str(args.coalescing_min_tokens),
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
        cwd=source_root,
        env=child_environment(source_root),
    )
    lines = [line for line in completed.stdout.splitlines() if line.startswith("CHILD_JSON ")]
    if len(lines) != 1:
        raise RuntimeError(
            f"{mode} child emitted {len(lines)} JSON records\n{completed.stdout}\n{completed.stderr}"
        )
    return json.loads(lines[0].removeprefix("CHILD_JSON "))


def parent(args: argparse.Namespace, workloads: tuple[Workload, ...]) -> None:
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
            "timing": "CUDA synchronized after every engine step; load and completed-prefix setup excluded",
            "effective_hit_rate": "1 - actual Prefill Query Tokens / logical timed Prompt Tokens",
            "current_commit": args.current_commit,
            "upstream_commit": args.upstream_commit,
            "coalescing_min_saved_tokens": args.coalescing_min_saved_tokens,
            "capacity_exclusions": (
                "4K x 8/16 require 136/272 logical pages before Decode, "
                "exceeding the 134-page upstream fixture; the 4K sweep uses fanout=4"
            ),
        },
        "environment": mode_results["full"][workloads[0].key][0]["environment"],
        "workloads": {},
    }
    for workload in workloads:
        summary = {}
        digest_sets = []
        for mode in MODES:
            samples = [
                sample
                for process_result in mode_results[mode][workload.key]
                for sample in process_result["results"][workload.key]["samples"]
            ]
            summary[mode] = _summarize(samples)
            digest_sets.append(tuple(summary[mode]["output_sha256"]))
        summary["outputs_match"] = len(set(digest_sets)) == 1
        summary["attribution"] = {
            "full_vs_upstream_req_s": (
                summary["full"]["request_throughput_req_s"]["p50"]
                / summary["upstream"]["request_throughput_req_s"]["p50"]
            ),
            "coalescing_vs_tree_only_req_s": (
                summary["full"]["request_throughput_req_s"]["p50"]
                / summary["tree_only"]["request_throughput_req_s"]["p50"]
            ),
        }
        report["workloads"][workload.key] = summary
        print(json.dumps({
            "completed": workload.key,
            "outputs_match": summary["outputs_match"],
            "upstream_req_s": summary["upstream"]["request_throughput_req_s"]["p50"],
            "tree_only_req_s": summary["tree_only"]["request_throughput_req_s"]["p50"],
            "full_req_s": summary["full"]["request_throughput_req_s"]["p50"],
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


def parse_args() -> tuple[argparse.Namespace, tuple[Workload, ...]]:
    parser = argparse.ArgumentParser(
        description="Prefix cache request-throughput and attribution benchmark."
    )
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--source-root")
    parser.add_argument("--source-head", default="unknown")
    parser.add_argument("--current-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--upstream-root")
    parser.add_argument("--current-commit", default="HEAD")
    parser.add_argument("--upstream-commit", default="bb823b3")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--coalescing-min-tokens", type=int, default=256)
    parser.add_argument(
        "--coalescing-min-saved-tokens",
        type=int,
        default=1280,
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--output-json")
    parser.add_argument(
        "--workload",
        action="append",
        help="name:pattern:prefix_tokens:fanout:arrival_ms:output_tokens",
    )
    args = parser.parse_args()
    workloads = tuple(Workload.parse(item) for item in args.workload) if args.workload else CORE_WORKLOADS
    if not Path(args.model).is_dir():
        parser.error(f"model snapshot is not a directory: {args.model}")
    if args.repeats < 1 or args.warmups < 0:
        parser.error("repeats must be positive and warmups non-negative")
    if any(
        item.pattern not in {"same_wave", "completed", "no_share"}
        or item.prefix_tokens < 1
        or item.fanout < 1
        or item.arrival_ms < 0
        or item.output_tokens < 1
        for item in workloads
    ):
        parser.error("invalid workload")
    if args.coalescing_min_saved_tokens < 0:
        parser.error("coalescing saved-token floor must be non-negative")
    if args.child:
        if args.mode is None or args.source_root is None:
            parser.error("child mode requires --mode and --source-root")
    else:
        if args.mode is not None:
            parser.error("--mode is reserved for child processes")
        if args.upstream_root is None:
            parser.error("parent mode requires --upstream-root")
    return args, workloads


if __name__ == "__main__":
    parsed, selected_workloads = parse_args()
    if parsed.child:
        child(parsed, selected_workloads)
    else:
        parent(parsed, selected_workloads)
