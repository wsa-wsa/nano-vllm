<p align="center">
<img width="300" src="assets/logo.png">
</p>

<p align="center">
<a href="https://trendshift.io/repositories/15323" target="_blank"><img src="https://trendshift.io/api/badge/repositories/15323" alt="GeeeekExplorer%2Fnano-vllm | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

# Nano-vLLM

A lightweight vLLM implementation built from scratch.

## Key Features

* 🚀 **Fast offline inference** - Comparable inference speeds to vLLM
* 📖 **Readable codebase** - A focused implementation with explicit runtime contracts
* ⚡ **Optimization Suite** - Prefix caching, Tensor Parallelism, Torch compilation, CUDA graph, etc.

## Installation

```bash
pip install git+https://github.com/GeeeekExplorer/nano-vllm.git
```

## Model Download

To download the model weights manually, use the following command:
```bash
huggingface-cli download --resume-download Qwen/Qwen3-0.6B \
  --local-dir ~/huggingface/Qwen3-0.6B/ \
  --local-dir-use-symlinks False
```

## Quick Start

See `example.py` for usage. The API mirrors vLLM's interface with minor differences in the `LLM.generate` method:
```python
from nanovllm import LLM, SamplingParams
llm = LLM("/YOUR/MODEL/PATH", enforce_eager=True, tensor_parallel_size=1)
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
prompts = ["Hello, Nano-vLLM."]
outputs = llm.generate(prompts, sampling_params)
outputs[0]["text"]
```

### Prefix and pinned-CPU KV cache

The Prefix runtime and its bounded pinned-CPU tier are opt-in and currently
support one GPU (`tensor_parallel_size=1`):

```python
llm = LLM(
    "/YOUR/MODEL/PATH",
    enable_prefix_cache=True,
    cpu_kv_cache_bytes=512 * 1024**2,
    cpu_kv_cache_max_inflight_transfers=2,
)

# Fixed-label gauges and lifetime counters; returns {"enabled": False}
# when the CPU tier is disabled.
snapshot = llm.tier_snapshot()
```

Pinned capacity is a hard limit and never falls back to pageable memory. The
runtime restores or recomputes CPU-resident prefixes using its measured cost
policy. Transfer failures only fall back when explicitly classified as
recoverable; other CUDA failures remain visible to the caller.

The TP=1 implementation includes generation-checked GPU/CPU leases,
transactional D2H and H2D copies on a dedicated CUDA stream, H2D
single-flight, pressure-driven offload/reclamation, H2D restore, partial-page COW,
and adaptive restore-versus-recompute decisions. `tier_snapshot()` reports
fixed-schema gauges, transfer/decision counters, and H2D, Prefill, and cached
read-only-query observations. It intentionally does not claim exact
GPU-hit/CPU-hit/miss classification or independent queue, device-copy, and
TTFT traces yet. The repository suite currently contains 155 passing tests,
including real-CUDA transfer and failure-convergence gates.

## Benchmark

See `bench.py` for benchmark.

The attribution/throughput workloads live in
`benchmarks/cache_throughput_benchmark.py` and
`benchmarks/tier_throughput_benchmark.py`. The smaller latency probes remain in
`benchmarks/prefix_cache_benchmark.py` and `benchmarks/tiered_kv_benchmark.py`.

### Cache benchmark method

The following results were measured on an NVIDIA RTX 4060 Laptop GPU with
Qwen3-0.6B in BF16, PyTorch 2.9.1+cu130, and CUDA 13.0. Every cell contains 15
timed samples: three fresh workload/mode processes, one warmup and five repeats
per process. Prefix uses the balanced order U/T/F, T/F/U, F/U/T; the tier uses
A/R/C, R/C/A, C/A/R. CUDA is synchronized after every engine step, model
loading is excluded, request tokens are fixed, and Greedy output SHA-256
digests match across every route. A workload never shares a process with a
different workload, preventing earlier tests from changing GPU warm state.

`upstream` is the actual `bb823b3` worktree, not the current Legacy mode.
`tree-only` enables the new Prefix Tree and partial COW but disables in-flight
coalescing. `full` enables producer/follower coalescing. Effective hit rate is
defined consistently across versions as one minus executed Prefill Query Token
divided by logical timed Prompt Token; it is not presented as an internal hit
counter.

```bash
git worktree add --detach /tmp/nanovllm-upstream-bb823b3 bb823b3
python benchmarks/cache_throughput_benchmark.py \
  --model /PATH/TO/QWEN3-0.6B \
  --upstream-root /tmp/nanovllm-upstream-bb823b3 \
  --current-commit 18159b8 --upstream-commit bb823b3 \
  --repeats 5 --warmups 1 \
  --output-json benchmarks/results/cache_throughput_optimized_rtx4060_20260820.json

python benchmarks/tier_throughput_benchmark.py \
  --model /PATH/TO/QWEN3-0.6B \
  --cpu-kv-cache-mib 512 --repeats 5 --warmups 1 \
  --output-json benchmarks/results/tier_throughput_optimized_rtx4060_20260820.json
```

### Functional attribution

Output length is one token here to isolate Prefill. Throughput ratio is
`experiment / baseline`; values above one are faster.

| Feature / workload | Correct baseline | Experiment | Baseline req/s | Experiment req/s | Ratio | Prefill Query Token |
|---|---|---|---:|---:|---:|---:|
| Partial-block reuse, completed 200-token prefix, fanout 4 | upstream whole-block Hash Cache | tree-only partial COW | 36.70 | 316.80 | **8.63x** | 804 -> 4 |
| In-flight coalescing, same-wave 1K prefix, fanout 8 | tree-only | full producer/follower | 12.70 | 39.87 | **3.14x** | 8200 -> 1032 |
| Completed aligned 1K prefix, fanout 8 | upstream Hash Cache | full | 204.08 | 189.12 | **0.93x** | 8 -> 8 |
| No shared prefix, 1K prompts, fanout 8 | upstream | full | 13.00 | 12.79 | **0.98x** | 8200 -> 8200 |
| Low-reuse same-wave 1K prefix, fanout 2 | upstream | full bypass | 8.02 | 7.84 | **0.98x** | 2050 -> 2050 |

This remains a mixed result rather than an unconditional speedup. Partial COW
and fanout 4+ coalescing are strong. Completed full-prefix reuse is 7.3% below
upstream in this run; no-share and fanout 2 are 1.6% and 2.3% below upstream.
The previously reported 28.9%/53% regressions did not reproduce once every
workload/mode received a fresh process; they were primarily process-position
and GPU warm-state bias.

### Optimization attribution

The pre-optimization snapshot is commit `1ecabfd`; both columns below were
rerun with the same isolated 15-sample method. Ratios use the upstream process
from the same run, not an absolute number collected at another temperature.

| Workload | Before | After | Measured change |
|---|---:|---:|---:|
| No-share full/upstream | 0.990x | 0.984x | -0.6 percentage points; no proven code win |
| 1K/128 full output throughput | 364.5 tok/s | 411.9 tok/s | **+13.0%** |
| 1K/128 full/upstream | 0.828x | 0.923x | residual gap cut from 17.2% to 7.7% |
| 1K/8 shared full req/s | 40.32 | 39.87 | -1.1%; shared gain retained |
| Partial COW full req/s | 313.58 | 319.81 | +2.0% |
| Tier 1K/8/128 Adaptive output | 382.7 tok/s, Restore | 397.5 tok/s, Recompute | **+3.9%**, crossover observed |

### Prefix length, fanout, and arrival rate

TTFT is P50/P95. With one output token it also equals end-to-end latency.

| Shared prefix / fanout | upstream req/s | tree-only req/s | full req/s | full/upstream | full TTFT ms | Query Token | Effective hit |
|---|---:|---:|---:|---:|---:|---:|---:|
| 256 / 8 | 33.05 | 33.75 | 90.70 | **2.74x** | 88.1 / 97.0 | 2056 -> 264 | 87.2% |
| 1K / 8 | 12.97 | 12.70 | 39.87 | **3.07x** | 199.4 / 216.7 | 8200 -> 1032 | 87.4% |
| 4K / 4 | 4.16 | 4.11 | 6.00 | **1.45x** | 653.9 / 733.5 | 16388 -> 4100 | 75.0% |

| 1K same-wave fanout | upstream req/s | tree-only req/s | full req/s | full/tree-only | full TTFT ms |
|---:|---:|---:|---:|---:|---:|
| 2 | 8.02 | 7.86 | 7.84 | 1.00x | 255.2 / 285.6 |
| 4 | 9.98 | 9.92 | 23.97 | **2.42x** | 164.4 / 171.7 |
| 8 | 12.97 | 12.70 | 39.87 | **3.14x** | 199.4 / 216.7 |
| 16 | 18.71 | 18.00 | 85.38 | **4.74x** | 187.1 / 190.1 |

| 1K fanout 8 arrival gap | upstream req/s | tree-only req/s | full req/s | full TTFT ms |
|---:|---:|---:|---:|---:|
| 0 ms | 12.97 | 12.70 | 39.87 | 199.4 / 216.7 |
| 10 ms | 41.63 | 40.44 | 40.47 | 43.2 / 155.1 |
| 50 ms | 20.20 | 19.91 | 20.00 | 46.1 / 155.6 |

At nonzero gaps, earlier requests can publish before later arrivals, so the
upstream Hash Cache also executes only 1032 Prefill Query Token. Coalescing no
longer provides the same-wave benefit and its scheduler overhead remains.

### Decode guard: 128 output tokens

| Mode | Request req/s | Output tok/s | TTFT ms P50/P95 | E2E ms P50/P95 | TPOT ms P50/P95 | Peak GPU allocated |
|---|---:|---:|---:|---:|---:|---:|
| upstream | 3.49 | 446.11 | 639.5 / 819.0 | 2295.4 / 2696.4 | 13.12 / 14.79 | 4.84 GiB |
| tree-only | 3.22 | 412.67 | 712.4 / 929.7 | 2481.4 / 3008.8 | 13.98 / 16.37 | 4.84 GiB |
| full | 3.22 | 411.86 | 704.6 / 883.7 | 2486.3 / 2887.8 | 14.03 / 15.78 | 4.84 GiB |

Long outputs bypass in-flight coalescing, so this table isolates the remaining
Prefix scheduler/transaction Decode cost. Output throughput improved 13.0%
from the isolated pre-optimization snapshot, but remains 7.7% below upstream;
TPOT P50/P95 remain 6.9%/6.7% slower. This residual negative result is not
hidden.

### Pinned-CPU tier throughput

Every timed wave starts from a CPU-only prefix (initial CPU candidate rate
100%, GPU candidate rate 0%). Producer Prefill and D2H setup are excluded from
request latency but retained in raw data. Coalescing is disabled to isolate
H2D single-flight. `Adaptive/best` compares request throughput with the faster
fixed policy, so values near one are desired.

| Graph workload | Adaptive req/s | Forced restore | Forced recompute | Adaptive/best | Adaptive TTFT ms | Query Token A/R/C | H2D ops / bytes / ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 256, fanout 8, output 1 | 179.51 | 196.28 | 31.59 | 0.915 | 44.6 / 65.2 | 8 / 8 / 2056 | 1 / 28 MiB / 4.0 |
| 1K, fanout 8, output 1 | 133.33 | 140.35 | 12.98 | 0.950 | 60.0 / 87.2 | 8 / 8 / 8200 | 4 / 112 MiB / 12.8 |
| 4K, fanout 4, output 1 | 31.12 | 31.70 | 4.31 | 0.982 | 128.5 / 150.6 | 4 / 4 / 16388 | 16 / 448 MiB / 52.9 |
| 1K, fanout 8, output 128 | 3.106 | 3.109 | 3.074 | **0.999** | 733.7 / 886.1 | 8200 / 8 / 8200 | 0 / 0 / 0 |

Every restoring route performs exactly one H2D per prefix page, independent
of waiter count, preserving single-flight. Adaptive restores the 256/1K/4K
short-output prefixes but recomputes the 1K/128 workload: this is the requested
load crossover. Long-output Adaptive reaches 397.5 tok/s versus 398.0 for
forced Restore and 393.5 for forced Recompute, or 99.88% of the best fixed
route. The shorter cases remain 8.5%, 5.0%, 1.8%, and (fanout 2) 9.7% below
their best fixed medians, so the policy is close but not uniformly optimal.

#### Exact-Prompt Tier fast path

When a CPU-tier entry covers the complete Prompt, the producer's final logits
are now retained in a pageable-CPU, hard-bounded LRU. After H2D materialization,
the follower reuses those logits and runs the normal sampler instead of
executing a redundant read-only Transformer pass. The cache is bounded by the
number of pinned-tier slots; partial-page COW is still committed before the
fast path. Its pageable logits storage is additional to, rather than charged
against, `cpu_kv_cache_bytes`; the bound is `slots * vocab_size * logit dtype`.
Prompts with an uncached suffix are deliberately ineligible.

The table below compares the current code with commit `29edeb4` using the same
fresh-process rotation, one warmup and 5 repeats per process (15 samples per
mode). Each wave contains 8 identical 256-token Prompts and starts CPU-only.

| Output / route | Before req/s | After req/s | Before / after TTFT P50 | Result |
|---|---:|---:|---:|---:|
| 1 token, Adaptive Restore | 517.2 | 1279.1 | 15.47 / 6.25 ms | **+147.3% req/s** |
| 1 token, Forced Restore | 505.2 | 1495.3 | 15.83 / 5.35 ms | **+196.0% req/s** |
| 1 token, Forced Recompute | 37.4 | 36.2 | 214.08 / 220.70 ms | -3.0%; unaffected path/noise |
| 128 tokens, Adaptive Recompute | 4.406 | 4.353 | 233.96 / 237.79 ms | -1.2%; no proven throughput gain |
| 128 tokens, Forced Restore | 5.073 | 4.991 | 15.42 / 6.61 ms | TTFT -57.2%, req/s -1.6% |

For the 128-token workload, Decode dominates: Adaptive correctly chooses
Recompute and output throughput is 564.0 before versus 557.1 tok/s after;
TPOT is 12.45 versus 12.59 ms. Thus this optimization proves a large short-
response/TTFT gain, not a long-output throughput gain. In the existing
prefix-plus-suffix fanout probe, throughput remained within roughly 1%, also
as expected. Graph and Eager single-follower ABBA runs both choose Restore for
the exact Prompt: 4.83 and 4.79 ms Adaptive TTFT respectively, versus 36.11
and 42.65 ms for Forced Recompute. All compared routes produced identical
Greedy output hashes.

Raw request-level samples, fixed token IDs, hashes, peak memory, D2H/H2D
counts, bytes, synchronized time, decisions, and P50/P95 aggregates are stored
in [optimized Prefix JSON](benchmarks/results/cache_throughput_optimized_rtx4060_20260820.json),
[pre-optimization Prefix JSON](benchmarks/results/cache_throughput_before_optimization_rtx4060_20260820.json),
[optimized Tier Graph JSON](benchmarks/results/tier_throughput_optimized_rtx4060_20260820.json),
[pre-optimization Tier long-output JSON](benchmarks/results/tier_throughput_before_optimization_long_rtx4060_20260820.json),
[Tier Eager JSON](benchmarks/results/tier_throughput_eager_rtx4060_20260820.json),
[Tier Eager single-request JSON](benchmarks/results/tier_throughput_eager_single_rtx4060_20260820.json),
[exact-Prompt pre-optimization throughput JSON](benchmarks/results/tier_exact_throughput_before_logits_rtx4060_20260820.json),
[exact-Prompt optimized throughput JSON](benchmarks/results/tier_exact_throughput_optimized_rtx4060_20260820.json),
[exact-Prompt Graph latency JSON](benchmarks/results/tier_exact_prompt_optimized_graph_rtx4060_20260820.json),
and [exact-Prompt Eager latency JSON](benchmarks/results/tier_exact_prompt_optimized_eager_rtx4060_20260820.json).
The 4K sweep uses fanout 4: 4K x 8/16 needs 136/272 logical pages before
Decode, beyond the 134-page upstream fixture. Results are local relative
measurements and should not be extrapolated to another model, GPU, or power
state.

### Regression coverage

`python -m unittest discover -v tests` runs 169 tests. The performance workloads
cover shared-prefix coalescing, no-share fallback, partial-page COW, D2H/H2D,
Graph/Eager execution, lifecycle cost, and adaptive materialization. The
correctness suite additionally covers generation reuse, stale completions,
single-flight fanout, cancellation, pressure eviction, host reclamation,
failure rollback, accounting convergence, and default-off Legacy behavior.
CUDA-specific tests skip automatically when CUDA pinned memory is unavailable.

**Original vLLM comparison configuration:**
- Hardware: RTX 4070 Laptop (8GB)
- Model: Qwen3-0.6B
- Total Requests: 256 sequences
- Input Length: Randomly sampled between 100–1024 tokens
- Output Length: Randomly sampled between 100–1024 tokens

**Performance Results:**
| Inference Engine | Output Tokens | Time (s) | Throughput (tokens/s) |
|----------------|-------------|----------|-----------------------|
| vLLM           | 133,966     | 98.37    | 1361.84               |
| Nano-vLLM      | 133,966     | 93.41    | 1434.13               |


## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=GeeeekExplorer/nano-vllm&type=Date)](https://www.star-history.com/#GeeeekExplorer/nano-vllm&Date)
